"""Re-evaluate a sparse joint size assignment against competing graph paths."""
import os
import numpy as np


class Replay:
    def __init__(self, dag, roots, delay, late, mix, arrival, partials,
                 endpoints, slack, scales, owner, edges, cell_delta, tran_delta,
                 cap_owner, cap_pin, cap_delta, *, first_order=True):
        self.dag, self.roots, self.delay, self.late = dag, roots, delay, late
        self.mix, self.arrival, self.partials = mix, arrival, partials
        self.endpoints, self.slack, self.scales = endpoints, slack, scales
        self.owner,self.edges = owner,edges
        self.cell_delta,self.tran_delta = cell_delta,tran_delta
        self.cap_owner,self.cap_pin,self.cap_delta = cap_owner,cap_pin,cap_delta
        self.kernel = None
        if first_order and os.environ.get('DSTA_GRAPH_KERNEL') == 'csr':
            from .graph_kernel import DirtyReplay
            self.kernel = DirtyReplay(self)

    def gain(self, selected):
        return self.endpoint_gain(self.arrivals(selected))

    def arrivals(self, selected):
        # Cell delay/transition differences are finite at the calibrated
        # operating point. Propagate slew and simultaneous load changes with
        # the local LUT partials, and reselect the hard winner at each vertex.
        dag = self.dag
        src,dst = dag.src,dag.dst
        n = dag.n
        cap = selected[self.cap_owner]
        load = np.bincount(self.cap_pin[cap],self.cap_delta[cap],minlength=n//2)
        hit = selected[self.owner]
        ix = self.edges[hit]
        if self.kernel is not None:
            at = self.kernel.arrival(load, ix, self.cell_delta[hit], self.tran_delta[hit])
        else:
            at = self.dense_arrival(load, ix, self.cell_delta[hit], self.tran_delta[hit])
        return at

    def dense_arrival(self, load, ix, cell, tran):
        dag = self.dag
        src,dst,n = dag.src,dag.dst,dag.n
        dx,dy,tx,ty = self.partials
        dl = load[dst//2]
        delay = self.delay + dy*dl
        transition = ty*dl
        delay[ix] += cell
        transition[ix] += tran
        sign = 1. if self.late else -1.
        at = np.full(n,-np.inf)
        np.maximum.at(at,self.roots[0],sign*self.roots[1])
        slew = np.zeros(n)
        for ix in dag.layers:
            a,b = src[ix],dst[ix]
            propagated = at[a]+sign*(delay[ix]+dx[ix]*slew[a])
            np.maximum.at(at,b,propagated)
            np.add.at(slew,b,self.mix[ix]*(transition[ix]+tx[ix]*slew[a]))
        return at

    def endpoint_slacks(self, at):
        sign = 1. if self.late else -1.
        ep = self.endpoints
        finite = np.isfinite(self.arrival[ep]) & np.isfinite(at[ep])
        after = self.slack.copy()
        after[finite] += sign*self.arrival[ep[finite]]-at[ep[finite]]
        return after

    def endpoint_gain(self, at):
        ep = self.endpoints
        after = self.endpoint_slacks(at)
        # Choose one rise/fall violation for each physical endpoint.
        _, pin = np.unique(ep//2,return_inverse=True)
        def metrics(x):
            by_pin = np.zeros(pin.max()+1)
            np.minimum.at(by_pin,pin,x)
            return by_pin.min(),by_pin.sum()
        if not len(pin):
            return 0.
        w,t = metrics(self.slack)
        nw,nt = metrics(after)
        s = self.scales
        if self.late:
            return (nw-w)*s['setup_wns']+(nt-t)*s['setup_tns']
        return sum(s['hold_'+k]*(min(0.,v+s['hold_'+k+'_tol'])-min(0.,old+s['hold_'+k+'_tol']))
                   for k,v,old in [('wns',nw,w),('tns',nt,t)])
