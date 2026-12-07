"""Optional fused CUDA NLDM operator using the active PyTorch stream."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

SOURCE = Path(__file__).with_name('graph_lut.cu')
BINARY = SOURCE.parents[1] / 'cache' / 'graph_lut_v1.so'


@lru_cache(maxsize=1)
def operator():
    f = ct.CDLL(str(BINARY)).graph_lut
    f.argtypes = [ct.c_int]*5 + [ct.c_void_p]*11
    f.restype = ct.c_int
    return f


def evaluate(bank, table, slew, cap, partials=True):
    import torch
    if table.ndim!=1 or table.shape!=slew.shape or table.shape!=cap.shape:
        raise ValueError('Expected one table, slew and load per query')
    if table.numel()>=2**31:
        raise ValueError('Split the query into 32-bit batches')
    dtype,device = bank.z.dtype,bank.z.device
    if dtype not in (torch.float32,torch.float64):
        raise ValueError('Unsupported NLDM precision')
    with torch.cuda.device(device):
        ids = table.to(device=device,dtype=torch.int64).contiguous()
        x,y = (t.to(device=device,dtype=dtype).contiguous() for t in (slew,cap))
        outputs = [torch.empty_like(x) for _ in range(3 if partials else 1)]
        pointers = [t.data_ptr() for t in (bank.x,bank.y,bank.z,bank.sizes,ids,x,y,*outputs)]
        if not partials:
            pointers.extend((None,None))
        status = operator()(int(dtype==torch.float64),len(ids),*bank.z.shape,*pointers,
                            torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f'CUDA NLDM launch returned status {status}')
        return tuple(outputs) if partials else outputs[0]


if __name__=='__main__':
    BINARY.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=BINARY.parent) as temp:
        path=Path(temp)/BINARY.name
        subprocess.run(['nvcc','-O3','--fmad=false','-shared','-Xcompiler','-fPIC',
                        '-gencode','arch=compute_80,code=[sm_80,compute_80]',
                        str(SOURCE),'-o',str(path)],check=True)
        path.replace(BINARY)
