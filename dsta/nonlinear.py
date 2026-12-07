"""Sparse, independent RF/min-max forward propagation for joint discrete ECOs."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import weakref

import numpy as np

I = ct.POINTER(ct.c_int32)
D = ct.POINTER(ct.c_double)
L = ct.POINTER(ct.c_int64)


class Bank(ct.Structure):
    _fields_ = [('offset', I), ('data', D)]


class Scene(ct.Structure):
    _fields_ = [(k, ct.c_int) for k in ('n', 'edges', 'sign')] + [
        (k, I) for k in ('levels','source','dest','inptr','fanin','outptr','fanout','id','kind','boundary_id')
    ] + [(k,D) for k in ('arrival','launch','delay','slew','cap','bd_x','bd_y')] + [
        ('delays',Bank), ('transitions',Bank)]


@lru_cache(maxsize=1)
def library():
    import hashlib
    source = Path(__file__).with_suffix('.cpp')
    cache = source.parents[1]/'cache'
    cache.mkdir(exist_ok=True)
    binary = cache/('nonlinear_'+hashlib.sha256(source.read_bytes()).hexdigest()[:16]+'.so')
    if not binary.exists():
        with TemporaryDirectory(dir=cache) as temp:
            staging = Path(temp)/binary.name
            subprocess.run(['c++','-O3','-ffp-contract=off','-std=c++17','-shared','-fPIC',source,'-o',staging],
                           check=True)
            staging.replace(binary)
    lib = ct.CDLL(str(binary))
    lib.make_scene.argtypes = [ct.POINTER(Scene)]
    lib.make_scene.restype = ct.c_void_p
    lib.free_scene.argtypes = [ct.c_void_p]
    lib.free_scene.restype = None
    lib.try_sizes.argtypes = [ct.c_void_p,ct.c_int,I,I,ct.c_int,I,D,ct.c_int,I,I,D,ct.c_int,I,D,ct.c_int,I,D,L,ct.c_int,ct.c_int]
    lib.try_sizes.restype = None
    lib.timing_adjoint.argtypes = [ct.c_void_p, ct.c_int, I, D, ct.c_double, D, D, D]
    lib.timing_adjoint.restype = None
    lib.trace_committed.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,I]
    lib.trace_committed.restype=ct.c_int
    lib.enable_edge_shifts.argtypes=[ct.c_void_p]
    lib.enable_edge_shifts.restype=None
    lib.get_edge_shifts.argtypes=[ct.c_void_p,ct.c_int,I,D]
    lib.get_edge_shifts.restype=None
    for fn in (lib.stage_boundary,lib.observe_boundary):
        fn.argtypes=[ct.c_void_p,ct.c_int,I,D,D]
        fn.restype=None
    lib.stage_poles.argtypes=[ct.c_void_p,ct.c_int,I,D,D]
    lib.stage_poles.restype=None
    lib.stage_cascade.argtypes=[ct.c_void_p,ct.c_int,I,I,D]
    lib.stage_cascade.restype=None
    lib.receiver_slews.argtypes=[ct.c_void_p,ct.c_int,I,D]
    lib.receiver_slews.restype=None
    lib.vertex_headroom.argtypes=[ct.c_void_p,ct.c_int,I,D,D]
    lib.vertex_headroom.restype=None
    return lib


class Ragged:
    """Static action-to-edge or action-to-driver incidence."""
    def __init__(self, owner, size, first, second):
        order = np.argsort(owner, kind='stable')
        self.ptr = np.r_[0,np.cumsum(np.bincount(owner,minlength=size))]
        self.first = np.ascontiguousarray(first[order], np.int32)
        self.second = np.ascontiguousarray(second[order])

    def get(self, indices):
        starts = self.ptr[indices]
        lengths = self.ptr[indices+1]-starts
        if not len(indices) or not lengths.sum():
            return self.first[:0], self.second[:0]
        if len(indices)==1:
            sl = slice(starts[0],starts[0]+lengths[0])
            return self.first[sl], self.second[sl]
        ix = np.arange(lengths.sum())+np.repeat(starts-(np.cumsum(lengths)-lengths),lengths)
        return self.first[ix],self.second[ix]


class NonlinearReplay:
    def __init__(self, replay, mode, loads, cell, ix, ids, target, tables, size, boundaries):
        self.arrays = []
        def ptr(a, pointer):
            a = np.ascontiguousarray(a, np.int32 if pointer is I else np.float64)
            self.arrays.append(a)
            return a.ctypes.data_as(pointer)
        context=getattr(replay,'build_context',None)
        def bank(items,which):
            if context:
                meta,data=context.lut_bank((replay.bank_slot,which),items)
                return Bank(ptr(meta,I),ptr(data,D))
            meta, values = [], []
            offset = 0
            for t in items:
                nx,ny = len(t.x),len(t.y)
                meta.append((offset,offset+nx,offset+nx+ny,nx,ny))
                values.extend((t.x,t.y,t.values.ravel()))
                offset += nx+ny+nx*ny
            return Bank(ptr(meta,I),ptr(np.concatenate(values) if values else [],D))

        dag = replay.dag
        src,dst,n = dag.src,dag.dst,dag.n
        m = mode
        sign = 1 if replay.late else -1
        def offsets(a):
            return np.r_[0,np.cumsum(np.bincount(a,minlength=n))]
        launch = np.full(n,-np.inf)
        np.maximum.at(launch,replay.roots[0],sign*replay.roots[1])
        slew = np.zeros(n)
        phys = len(loads)
        slew[:2*phys] = loads[:,3*m+1:3*m+3].ravel()
        cap = np.zeros(n//2)
        cap[:phys] = loads[:,3*m]
        ids0 = np.full(len(src),-1)
        ids0[ix] = ids
        kind = cell.astype(np.int32)
        bd_x,bd_y = np.zeros(len(src)),np.zeros(len(src))
        tid = np.full(len(src),-1)
        banks = [list(t) for t in tables]
        table_offsets=[{},{}]
        def intern(i,table):
            ref=id(table)
            if ref not in table_offsets[i]:
                table_offsets[i][ref]=len(banks[i])
                banks[i].append(table)
            return table_offsets[i][ref]
        for edge, role, delay, transition, x, y in boundaries:
            kind[edge] = 3 if role=='check' else 2
            ids0[edge] = intern(0,delay)
            if transition:
                tid[edge] = intern(1,transition)
            bd_x[edge],bd_y[edge] = x,y
        # A virtual boundary without a matched table is always uncertain.
        kind[(ids0<0)&((src>=2*phys)|(dst>=2*phys))] = 4
        scene = Scene(n,len(src),sign)
        csr=context.csr(replay.bank_slot[0],dag.levels,src,dst) if context else (
                offsets(dst),np.argsort(dst,kind='stable'),offsets(src),dst[np.argsort(src,kind='stable')])
        args = (dag.levels,src,dst,*csr,ids0,kind,tid,sign*replay.arrival,launch,
                replay.delay,slew,cap,bd_x,bd_y)
        for (name,pointer),a in zip(Scene._fields_[3:-2],args):
            setattr(scene,name,ptr(a,pointer))
        scene.delays,scene.transitions = [bank(items,i) for i,items in enumerate(banks)]
        lib = library()
        self.node_count=n
        self.work = lib.make_scene(ct.byref(scene))
        self.finalizer = weakref.finalize(self,lib.free_scene,self.work)
        self.master = Ragged(replay.owner,size,replay.edges,np.asarray(target,np.int32))
        self.load = Ragged(replay.cap_owner,size,replay.cap_pin,np.asarray(replay.cap_delta,np.float64))
        self.end = np.ascontiguousarray(replay.endpoints,np.int32)
        self.delta = np.zeros(len(self.end))
        self.stats = np.zeros(8,np.int64)
        self.original_ids = ids0.astype(np.int32)
        self.committed = frozenset()
        self.strategy = 0
        self.slack = replay.slack
        _,self.pin = np.unique(self.end//2,return_inverse=True)
        self.by_pin = np.zeros(len(np.unique(self.pin)))
        self.scales = replay.scales
        self.late = replay.late
        self.reference = self.loss(self.slack)
        self.tags=None

    def adjoint(self, seeds, window):
        """Electrical sensitivities at the committed state, seeded per RF vertex."""
        seeds = np.ascontiguousarray(seeds, dtype=np.float64)
        if seeds.shape != (self.node_count,) or window < 0 or not np.isfinite(window):
            raise ValueError('Expected one seed per RF vertex and a nonnegative finite window')
        nodes = np.flatnonzero(seeds).astype(np.int32)
        values = np.ascontiguousarray(seeds[nodes])
        outputs = [np.zeros(n) for n in (len(self.original_ids), len(self.original_ids), self.node_count//2)]
        library().timing_adjoint(self.work, len(nodes), nodes.ctypes.data_as(I), values.ctypes.data_as(D),
                                 window, *(v.ctypes.data_as(D) for v in outputs))
        return tuple(outputs)

    def attach_tags(self,tags):
        self.tags=tags
        self.edge_shift=np.zeros(len(tags.edges))
        self.reference=self.loss(tags.tighten(self.slack.copy(),self.edge_shift))
        library().enable_edge_shifts(self.work)

    def boundary(self,nodes,observations=None):
        nodes=np.ascontiguousarray(nodes,np.int32)
        if np.any((nodes<0)|(nodes>=self.node_count)):
            raise IndexError('Receiver outside timing graph')
        if observations is None:
            values=[np.empty(len(nodes)) for _ in range(2)]
            fn=library().observe_boundary
        else:
            values=[np.ascontiguousarray(v,np.float64) for v in observations]
            if len(values)!=2 or any(v.shape!=nodes.shape for v in values):
                raise ValueError('Receiver boundary vector dimension mismatch')
            fn=library().stage_boundary
        fn(self.work,len(nodes),nodes.ctypes.data_as(I),*(v.ctypes.data_as(D) for v in values))
        return values

    def slacks(self):
        slack=self.slack+self.delta
        if self.tags is not None:
            e=self.tags.edges
            library().get_edge_shifts(self.work,len(e),e.ctypes.data_as(I),self.edge_shift.ctypes.data_as(D))
            self.tags.tighten(slack,self.edge_shift)
        return slack

    def trace(self,node):
        capacity=64
        while True:
            points=np.empty(capacity,np.int32)
            count=library().trace_committed(self.work,int(node),capacity,points.ctypes.data_as(I))
            if count>=0: return points[:count]
            capacity*=2

    def loss(self,slacks):
        if not len(slacks):
            return 0.
        self.by_pin.fill(0.)
        np.minimum.at(self.by_pin,self.pin,slacks)
        w,t = self.by_pin.min(),self.by_pin.sum()
        s = self.scales
        if self.late:
            return w*s['setup_wns']+t*s['setup_tns']
        return min(0.,w+s['hold_wns_tol'])*s['hold_wns']+min(0.,t+s['hold_tns_tol'])*s['hold_tns']

    def gain(self,indices,branch=None,commit=False,permutation=None,wire=None,cascade=None):
        if (branch is not None or wire is not None) and commit:
            raise ValueError('Structural commits need native RC re-anchoring')
        ids = np.asarray(indices,dtype=np.intp)
        selection = frozenset(ids) if self.committed or commit else None
        removed = None
        if self.committed:
            removed = np.fromiter(self.committed-selection,np.intp)
            ids = np.fromiter(selection-self.committed,np.intp)
        edge,table = self.master.get(ids)
        pin,cap = self.load.get(ids)
        if removed is not None and len(removed):
            old_edges,_=self.master.get(removed)
            old_pins,old_caps=self.load.get(removed)
            edge=np.concatenate((old_edges,edge))
            table=np.concatenate((self.original_ids[old_edges],table))
            pin=np.concatenate((old_pins,pin))
            cap=np.concatenate((-old_caps,cap))
        if permutation is not None:
            pe,pt,pp,pc=permutation
            edge=np.concatenate((edge,pe));table=np.concatenate((table,pt))
            pin=np.concatenate((pin,pp));cap=np.concatenate((cap,pc))
        if branch is None:
            be,bt,bc = self.end[:0],self.end[:0],self.delta[:0]
        else:
            group=branch if isinstance(branch,list) else [branch]
            drivers,changes,edges,tables,subcap=zip(*group)
            be,bt,bc=np.concatenate(edges),np.concatenate(tables),np.concatenate(subcap)
            pin=np.concatenate((pin,np.asarray(drivers,np.int32)))
            cap=np.concatenate((cap,np.asarray(changes,np.float64)))
        we, wd = (self.end[:0], self.delta[:0]) if wire is None else wire[:2]
        if wire is not None and len(wire)==4:
            old,next_=wire[2:]
            use=old>=0
            ids=np.ascontiguousarray(we[use],np.int32)
            if len(ids):
                library().stage_poles(self.work,len(ids),ids.ctypes.data_as(I),
                    np.ascontiguousarray(old[use]).ctypes.data_as(D),np.ascontiguousarray(next_[use]).ctypes.data_as(D))
        if cascade is not None:
            if commit or not branch:raise ValueError("A cascade requires speculative first-stage branches")
            ce,ct,cc=cascade
            library().stage_cascade(self.work,len(ce),ce.ctypes.data_as(I),ct.ctypes.data_as(I),cc.ctypes.data_as(D))
        self.stats.fill(0)
        library().try_sizes(self.work,len(edge),edge.ctypes.data_as(I),table.ctypes.data_as(I),
                            len(pin),pin.ctypes.data_as(I),cap.ctypes.data_as(D),len(be),
                            be.ctypes.data_as(I),bt.ctypes.data_as(I),bc.ctypes.data_as(D),len(we),
                            we.ctypes.data_as(I),wd.ctypes.data_as(D),len(self.end),
                            self.end.ctypes.data_as(I),self.delta.ctypes.data_as(D),self.stats.ctypes.data_as(L),int(commit),self.strategy)
        if commit:
            self.committed=selection
        return self.loss(self.slacks())-self.reference
