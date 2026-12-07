"""Portable graph cache containing only numeric arrays and JSON metadata."""
from pathlib import Path
import json
import os
from tempfile import NamedTemporaryFile

import numpy as np

from .forward_sta import Table

ARRAYS = ('src','dst','dt','st','net','wire','wire_r','launch','level','cap','cap_delta')


def save(path,g):
    arrays = {k:getattr(g,k) for k in ARRAYS}
    for k in ('names','net_names'):
        arrays[k] = np.frombuffer('\n'.join(getattr(g,k)).encode(),dtype=np.uint8)
    meta = {k:getattr(g,k) for k in ('inputs','outputs','output_nets','checks','signature')}
    meta['counts'] = {k:g.stats[k] for k in ('instances','nets','pins','rf_arcs','levels')}
    arrays['meta'] = np.frombuffer(json.dumps(meta).encode(),dtype=np.uint8)
    arrays['shape'] = np.array([t.values.shape for t in g.tables])
    for key in ('x','y','values'):
        arrays[key] = np.concatenate([getattr(t,key).ravel() for t in g.tables])
    path.parent.mkdir(exist_ok=True,parents=True)
    with NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp = Path(f.name)
        try:
            np.savez(f,**arrays)
            f.flush()
            os.replace(tmp,path)
        finally:
            tmp.unlink(missing_ok=True)


def restore(path,g):
    with np.load(path,allow_pickle=False) as data:
        meta = json.loads(data['meta'].tobytes())
        if meta['signature']!=g.signature:
            raise ValueError('Graph cache fingerprint mismatch')
        for k in ARRAYS:
            setattr(g,k,data[k])
        for k in ('names','net_names'):
            setattr(g,k,data[k].tobytes().decode().splitlines())
        for k in ('inputs','outputs','output_nets','checks'):
            setattr(g,k,meta[k])
        nx,ny = data['shape'].T
        parts = [np.split(data[k],np.cumsum(lengths)[:-1])
                 for k,lengths in [('x',nx),('y',ny),('values',nx*ny)]]
        g.tables = [Table(x,y,z) for x,y,z in zip(*parts)]
    return meta['counts']
