"""CPU dual-CSR replay. Build the optional binary with python -m dsta.graph_kernel."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

SOURCE = Path(__file__).with_suffix('.cpp')
BINARY = SOURCE.parents[1] / 'cache' / 'graph_kernel_v1.so'
I = ct.POINTER(ct.c_int32)
D = ct.POINTER(ct.c_double)
U = ct.POINTER(ct.c_uint8)


class Graph(ct.Structure):
    _fields_ = [('nodes', ct.c_int)] + [
        (k, I) for k in ('order', 'in_start', 'in_edge', 'source', 'out_start', 'out_dst')
    ] + [(k, D) for k in ('nominal', 'launch', 'delay', 'mix', 'dx', 'dy', 'tx', 'ty')]


@lru_cache(maxsize=1)
def library():
    lib = ct.CDLL(str(BINARY))
    lib.replay_dirty.argtypes = [ct.POINTER(Graph), ct.c_double, D, D, D, U, D]
    lib.replay_dirty.restype = ct.c_int
    return lib


class DirtyReplay:
    def __init__(self, replay):
        dag = replay.dag
        src, dst = dag.src, dag.dst
        def offsets(nodes):
            return np.r_[0, np.cumsum(np.bincount(nodes, minlength=dag.n))]
        self.sign = 1. if replay.late else -1.
        launch = np.full(dag.n, -np.inf)
        np.maximum.at(launch, replay.roots[0], self.sign * replay.roots[1])
        self.graph = Graph(nodes=dag.n)
        # Keep every backing array alive for the lifetime of the C view.
        self.arrays = []
        buffers = (np.argsort(dag.levels, kind='stable'), offsets(dst), np.argsort(dst, kind='stable'),
                   src, offsets(src), dst[np.argsort(src, kind='stable')], self.sign * replay.arrival,
                   launch, replay.delay, replay.mix, *replay.partials)
        if max(dag.n, len(src)) > np.iinfo(np.int32).max:
            raise ValueError('Graph exceeds 32-bit CSR index range')
        for (name, ptr), buf in zip(Graph._fields_[1:], buffers):
            a = np.ascontiguousarray(buf, dtype=np.int32 if ptr is I else np.float64)
            self.arrays.append(a)
            setattr(self.graph, name, a.ctypes.data_as(ptr))
        self.destination = dst
        self.evaluations = 0
        self.visited = 0

    def arrival(self, load, edges, cell, transition):
        n = self.graph.nodes
        dirty = np.zeros(n, dtype=np.uint8)
        dirty.reshape(-1, 2)[load != 0] = 1
        dirty[self.destination[edges]] = 1
        delay = np.zeros(len(self.destination))
        slew = np.zeros_like(delay)
        delay[edges], slew[edges] = cell, transition
        at = np.empty(n)
        self.visited += library().replay_dirty(ct.byref(self.graph), self.sign, load.ctypes.data_as(D),
                        delay.ctypes.data_as(D), slew.ctypes.data_as(D), dirty.ctypes.data_as(U), at.ctypes.data_as(D))
        self.evaluations += 1
        return at


if __name__ == '__main__':
    BINARY.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=BINARY.parent) as temp:
        output = Path(temp) / BINARY.name
        subprocess.run(['c++', '-O3', '-std=c++17', '-fPIC', '-shared', '-ffp-contract=off',
                        str(SOURCE), '-o', str(output)], check=True)
        output.replace(BINARY)
