"""Levelized native-delay sensitivity graph. Values use ps and fF."""
import csv
import os

import numpy as np
from .forward_sta import condition


def table_rows(path):
    with path.open() as f:
        yield from csv.reader(f, delimiter='\t', quoting=csv.QUOTE_NONE)


def scene_arrays(folder,scene,*,indexed_conditions=False):
    path = folder/(scene+'.edges.bin')
    if path.is_file():
        # Tcl i and q specify little-endian 32-bit integer / IEEE binary64.
        layout = np.dtype([(k,'<i4') for k in ('src','dst','cell')] +
                          [(k,'<f8') for k in ('late','early')] + [('cond','<i4')])
        if path.stat().st_size % layout.itemsize:
            raise ValueError('Incomplete native edge record')
        edge = np.fromfile(path,dtype=layout)
        names = (folder/(scene+'.conditions')).read_text().splitlines()
        if edge.size and (edge['cond'].min()<0 or edge['cond'].max()>=len(names)):
            raise ValueError('Unknown native arc condition')
        labels=np.asarray([condition(v) for v in names],dtype=object)
        conditions=(labels,edge['cond']) if indexed_conditions else labels[edge['cond']]
        loads = np.fromfile(folder/(scene+'.loads.bin'),dtype='<f8').reshape(-1,6)
        return edge['src'],edge['dst'],edge['cell'].astype(bool),[edge['late'],edge['early']],conditions,loads
    records = list(table_rows(folder/(scene+'.edges')))
    a,b,kind,late,early,cond = zip(*records) if records else ((),)*6
    return (np.asarray(a,dtype=int),np.asarray(b,dtype=int),np.asarray(kind, dtype=str)=='1',
            [np.asarray(late,dtype=float),np.asarray(early,dtype=float)],
            [condition(c) for c in cond],np.loadtxt(folder/(scene+'.loads'),ndmin=2))


class TimingDAG:
    def __init__(self, levels, src, dst):
        self.src, self.dst = src, dst
        self.levels = levels
        self.n = len(levels)
        if self.n % 2 or src.shape != dst.shape or np.any(src < 0) or np.any(dst < 0) or np.any(src >= self.n) or np.any(dst >= self.n):
            raise ValueError('Invalid rise/fall vertex IDs')
        if np.any(levels[src] >= levels[dst]):
            raise ValueError('Non-levelized edge')
        order = np.argsort(levels[dst], kind='stable')
        self.layers = np.split(order, np.flatnonzero(np.diff(levels[dst[order]])) + 1)

    def forward(self, roots, delay, late, window, smooth=True):
        src, dst = self.src, self.dst
        sign = 1 if late else -1
        at = np.full(self.n, -np.inf)
        np.maximum.at(at, roots[0], sign * roots[1])
        weights = np.zeros(len(src)) if smooth else None
        for idx in self.layers:
            a, b = src[idx], dst[idx]
            proposed = at[a] + sign * delay[idx]
            np.maximum.at(at, b, proposed)
            if not smooth:
                continue
            active = idx[np.isfinite(proposed) & (proposed >= at[b] - window)]
            if active.size:
                _, inv, counts = np.unique(dst[active], return_inverse=True, return_counts=True)
                weights[active] = 1. / counts[inv]
        return sign*at, weights

    def reverse(self, seeds, weights, dx, dy, tx, ty, slew_seeds=None):
        # dx/dy are delay partials wrt input slew/output load. tx/ty are
        # transition partials. Native slew offsets are constant in this VJP.
        at = seeds.copy()
        slew = np.zeros(self.n) if slew_seeds is None else slew_seeds.copy()
        load = np.zeros(self.n)
        d_delay, d_transition = np.zeros_like(weights), np.zeros_like(weights)
        for idx in reversed(self.layers):
            a,b = self.src[idx],self.dst[idx]
            d_delay[idx] = da = at[b] * weights[idx]
            d_transition[idx] = ds = slew[b] * weights[idx]
            np.add.at(at,a,da)
            np.add.at(slew,a,da*dx[idx] + ds*tx[idx])
            np.add.at(load,b,da*dy[idx] + ds*ty[idx])
        return d_delay, d_transition, load.reshape(-1,2).sum(axis=1)


def endpoint_data(rows, late, scales, period, n):
    # OpenSTA may emit the same pin for multiple path groups. TNS charges
    # its worst slack once. Retain all observed launch boundary values.
    roots, ends = {}, {}
    for mm, pin, rf, slack, root, rr, arrival, actual in rows:
        if (mm == 'max') != late:
            continue
        i, j = 2*int(pin)+int(rf), 2*int(root)+int(rr)
        a, s = float(arrival), float(slack)
        roots[j] = (max if late else min)(roots.get(j,a),a)
        if pin not in ends or s < ends[pin][1]:
            ends[pin] = i,s,float(actual)
    data = list(ends.values())
    ids = np.asarray([v[0] for v in data],dtype=np.int64)
    slacks = np.asarray([v[1] for v in data])
    native_at = np.asarray([v[2] for v in data])
    seed = np.zeros(n)
    if len(ids) and period is not None:
        kind = 'setup_' if late else 'hold_'
        # A narrower window for densely clustered worst endpoints.
        spread = np.quantile(slacks,.05)-slacks.min()
        window = max(.25,min(.01*period,spread))
        tns = np.minimum(0.,slacks).sum()
        guard = 0. if late else .5*scales['hold_wns_tol']
        active = (slacks <= slacks.min()+window) & (slacks < -guard)
        debt = late or tns < -.8*scales['hold_tns_tol']
        seed[ids] = (scales[kind+'tns']*(slacks<0)*debt +
                     scales[kind+'wns']*active/max(1,active.sum())) * (-1 if late else 1)
    else:
        window = 1.
    return (np.asarray(list(roots),dtype=int),np.asarray(list(roots.values()))), ids, native_at, seed, window


class TableBank:
    """Batched bilinear NLDM values and analytical partials, with extrapolation."""
    def __init__(self, tables, device='cpu', dtype=None):
        import torch
        self.device = device
        dtype = dtype or torch.float64
        nx = max(len(t.x) for t in tables)
        ny = max(len(t.y) for t in tables)
        x = np.full((len(tables),nx),np.inf)
        y = np.full((len(tables),ny),np.inf)
        z = np.zeros((len(tables),nx,ny))
        sizes = []
        for i,t in enumerate(tables):
            a,b = len(t.x),len(t.y)
            x[i,:a], y[i,:b], z[i,:a,:b] = t.x,t.y,t.values
            sizes.append((a-2,b-2))
        self.x,self.y,self.z = [torch.as_tensor(v,device=device,dtype=dtype) for v in (x,y,z)]
        self.sizes = torch.as_tensor(sizes, device=device)
        self.fused = os.getenv('DSTA_LUT_KERNEL')=='fused' and self.z.is_cuda

    def __call__(self, table, slew, cap, *, signed=False):
        import torch
        if self.fused and not signed:
            from .graph_cuda import evaluate
            return evaluate(self,table,slew,cap)
        i = torch.minimum(((slew[:,None]>=self.x[table]).sum(1)-1).clamp_min(0),self.sizes[table,0])
        j = torch.minimum(((cap[:,None]>=self.y[table]).sum(1)-1).clamp_min(0),self.sizes[table,1])
        hx = self.x[table,i+1]-self.x[table,i]
        hy = self.y[table,j+1]-self.y[table,j]
        u = (slew-self.x[table,i])/hx
        v = (cap-self.y[table,j])/hy
        a,b = self.z[table,i,j],self.z[table,i,j+1]
        c,d = self.z[table,i+1,j],self.z[table,i+1,j+1]
        left,right = a+(b-a)*v,c+(d-c)*v
        value = left+(right-left)*u
        if signed:
            return value, (right-left)/hx, ((1-u)*(b-a)+u*(d-c))/hy
        return value.clamp_min(0), (right-left)/hx*(value>0), ((1-u)*(b-a)+u*(d-c))/hy*(value>0)

    def value(self, table, slew, cap):
        if self.fused:
            from .graph_cuda import evaluate
            return evaluate(self,table,slew,cap,False)
        return self(table,slew,cap)[0]
