"""Fused FP64 forward sweep. Training and derivatives use the PyTorch CUDA graph."""
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch

SOURCE = Path(__file__).with_name('design_forward.cu')
_headers = ('rc_waveform.hpp', 'native_reverse.hpp', 'native_groups.cuh')
_digest = sha256(SOURCE.read_bytes() + b''.join(SOURCE.with_name(h).read_bytes() for h in _headers))
BINARY = SOURCE.parents[1]/'cache'/('design_cuda_'+_digest.hexdigest()[:12]+'.so')


@lru_cache(maxsize=1)
def operator():
    fn = ct.CDLL(str(BINARY)).dsta_forward
    fn.argtypes = [ct.c_int]*6 + [ct.c_void_p]*23
    fn.restype = ct.c_int
    return fn


def pack(timer):
    g = timer.g
    groups = np.tile([0,1],len(g.names))
    for _,ep,ck,_ in g.checks:
        groups[ep],groups[ck] = 4+ep%2,2+ck%2
    def upload(values):
        return torch.as_tensor(np.ascontiguousarray(values),device=timer.device)
    src,dst,level = (upload(x) for x in (g.src,g.dst,g.level))
    # A stable sort preserves RF arc order for exact ties in the differentiable backend.
    order = torch.argsort(level[dst//2]*(2*len(g.names))+dst,stable=True)
    nodes,fanins = torch.unique_consecutive(dst[order],return_counts=True)
    ptr = torch.cat((fanins.new_zeros(1),fanins.cumsum(0)))
    pack_nodes = torch.stack((nodes,upload(groups)[nodes]),dim=1)
    launches = torch.where(upload(g.launch),upload(timer.clock_ids)[src],0)
    # Root arrivals are initialized by the SDC. A root has a single clockless
    # tag, so the CUDA sweep can skip loading/clearing its candidate workspace.
    roots = torch.zeros(2*len(g.names),device=timer.device,dtype=torch.bool)
    pins = np.fromiter(g.inputs.values(),dtype=np.int64)
    roots[upload((2*pins[:,None]+np.arange(2)).ravel())] = True
    roots[dst] = False
    launches = torch.where((launches==0)&roots[src],-2,launches)
    arcs = torch.stack((src[order],upload(g.net)[order],upload(g.dt)[order],upload(g.st)[order],
                        launches[order],order),dim=1)
    wire = torch.stack((upload(g.wire)[order],upload(g.wire_r)[order]),dim=1)
    _,counts = torch.unique_consecutive(level[nodes//2],return_counts=True)
    layers = []
    start = 0
    for count in counts.tolist():
        layers.append((count,pack_nodes[start:],ptr[start:],arcs,wire))
        start += count
    return layers


def sweep(timer,caps,ext,shift,input_slew,model,width):
    bank = timer.bank
    late,ls = timer.initial(True,caps,input_slew)
    early,es = timer.initial(False,caps,input_slew)
    late_tags = torch.empty(len(ls) if width==1 else (len(ls),width),dtype=torch.long,device=timer.device)
    late_extra = None if width==1 else ls.new_empty((len(ls),width-1))
    early_extra = None if width==1 else es.new_empty((len(es),width-1))
    if width==1:
        late_tags.zero_()
    early_tags = torch.zeros_like(late_tags) if width==1 else torch.empty_like(late_tags)
    db,sb = model.local_biases(timer.device) if model is not None and model.local else (None,None)
    if model is None:
        weights = [None]*len(timer.level_ids)
    else:
        weights = model.cuda_weights(timer)
    with torch.cuda.device(timer.device):
        stream = torch.cuda.current_stream().cuda_stream
        for (n,nodes,row,arcs,wire),coeff in zip(timer.cuda_layers,weights):
            arrays = nodes,row,arcs,wire,bank.x,bank.y,bank.z,bank.sizes,caps,ext,shift,coeff,late,early,ls,es,late_tags,early_tags,db,sb,late_extra,early_extra
            status = operator()(n,bank.z.shape[1],bank.z.shape[2],int(bool(timer.g.sdc.max_delays)),caps.shape[-1],width,
                                *(v.data_ptr() if v is not None else None for v in arrays),stream)
            if status:
                raise RuntimeError(f'DSTA forward kernel launch failed with CUDA status {status}')
    return (late,ls,late_tags,late_extra),(early,es,early_tags,early_extra)


@lru_cache(maxsize=1)
def choose_operator():
    fn = ct.CDLL(str(BINARY)).dsta_choose
    fn.argtypes = [ct.c_int]*6 + [ct.c_void_p]*9
    fn.restype = ct.c_int
    return fn


def choose_launch(timer,check,origins,at,ck,extra):
    pins = timer.check_indices[check][0]
    result = at.new_empty(len(pins))
    arrays = pins,timer.capture_ids[check],timer.clock_paths,origins,at,ck,extra,result
    with torch.cuda.device(timer.device):
        status = choose_operator()(len(pins),origins.shape[1],timer.clock_paths.shape[1],
                                   at.shape[1] if at.ndim==2 else 1,ck.shape[1] if ck.ndim==2 else 1,
                                   int(check=='setup'),*(a.data_ptr() for a in arrays),
                                   torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(f'DSTA endpoint kernel launch failed with CUDA status {status}')
    return result


def wire_graph(jobs,device):
    from itertools import chain
    def upload(data,dtype):
        return torch.as_tensor(np.asarray(data,dtype=dtype),device=device)
    def flatten(field,dtype):
        return upload(list(chain.from_iterable(j[field] for j in jobs)),dtype)
    offsets = np.cumsum([0]+[len(j[1]) for j in jobs])
    n,total = len(jobs),int(offsets[-1])
    ptr,pins = upload(offsets,np.int64),flatten(1,np.int64)
    xy,cap = flatten(2,np.float64),flatten(3,np.float64)
    rc = upload([j[4] for j in jobs],np.float64)
    ports = flatten(5,np.int64)
    tree = torch.empty((2,total),device=device,dtype=torch.long)
    work = torch.empty((4,total),device=device,dtype=torch.float64)
    loads,edges = work.new_empty(n),work.new_empty((2*(total-n),7))
    fn = ct.CDLL(str(BINARY)).dsta_rc
    fn.argtypes = [ct.c_int]+[ct.c_void_p]*11
    fn.restype = ct.c_int
    with torch.cuda.device(device):
        args = ptr,pins,xy,rc,cap,ports,tree,work,loads,edges
        status = fn(n,*(v.data_ptr() for v in args),torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f'CUDA RC kernel launch failed with status {status}')
    return edges,loads


if __name__=='__main__':
    BINARY.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=BINARY.parent) as folder:
        out = Path(folder)/BINARY.name
        # Embed native code for the installed GPUs so a fresh process does
        # not have to JIT the RC solver. PTX keeps the binary portable.
        targets = ['-gencode', 'arch=compute_70,code=compute_70']
        supported = subprocess.check_output(['nvcc', '--list-gpu-code'],text=True).split()
        for major,minor in sorted({torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())}):
            arch=f'{major}{minor}'
            if f'sm_{arch}' in supported:
                targets.extend(['-gencode',f'arch=compute_{arch},code=sm_{arch}'])
        subprocess.run(['nvcc','-std=c++14','-O3','--fmad=false','-shared','-Xcompiler','-fPIC',
                        *targets,str(SOURCE),'-o',str(out)],check=True)
        out.replace(BINARY)

    from .native_design import build
    build()
