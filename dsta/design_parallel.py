"""Batched construction of placement RC, RF arcs and topological levels."""
from collections import defaultdict

import numpy as np
import torch


def wire_graph(jobs, device):
    # Nets with the same pin count follow identical Prim/Elmore steps in parallel.
    groups = defaultdict(list)
    counts = []
    for job in jobs:
        size = len(job[1])
        groups[size].append(job)
        counts.append(2*(size-1))
    starts = np.cumsum(np.r_[0,counts[:-1]])
    edges = torch.empty((sum(counts),7),dtype=torch.float64,device=device)
    caps = torch.empty(len(jobs),dtype=torch.float64,device=device)
    for size,items in groups.items():
        net,pins,xy,loads,rc,outputs = zip(*items)
        def tensor(data,dtype):
            return torch.as_tensor(np.asarray(data),dtype=dtype,device=device)
        ids = tensor(net,torch.long)
        cap = tensor(loads,torch.float64)
        if size==1:
            caps[ids] = cap[:,0]
            continue
        pins = tensor(pins,torch.long)
        x,y = tensor(xy,torch.float64).unbind(2)
        r,c = tensor(rc,torch.float64).T
        outs = tensor(outputs,torch.long)
        batch = torch.arange(len(items),device=device)
        parent = torch.zeros_like(pins)
        length = torch.zeros_like(x)
        used = torch.zeros_like(pins,dtype=torch.bool)
        used[:,0] = True
        best = (x-x[:,:1]).abs()+(y-y[:,:1]).abs()
        order = []
        for _ in range(1,size):
            child = best.masked_fill(used,torch.inf).argmin(1)
            length[batch,child] = best[batch,child]
            used[batch,child] = True
            order.append(child)
            dist = (x-x[batch,child,None]).abs()+(y-y[batch,child,None]).abs()
            improve = ~used & (dist<best)
            best = torch.where(improve,dist,best)
            parent = torch.where(improve,child[:,None],parent)
        for child in reversed(order):
            p = parent[batch,child]
            outs[batch,p] += outs[batch,child]
            cap[batch,p] += cap[batch,child]+c*length[batch,child]
        caps[ids] = cap[:,0]
        delay,resistance = torch.zeros_like(x),torch.zeros_like(x)
        for child in order:
            p = parent[batch,child]
            segment = length[batch,child]
            delay[batch,child] = delay[batch,p]+r*segment*(cap[batch,child]+.5*c*segment)
            resistance[batch,child] = resistance[batch,p]+r*segment*outs[batch,child]/outs[:,0].clamp_min(1)
        visit = torch.stack(order,1).repeat_interleave(2,1)
        width = 2*(size-1)
        column = torch.arange(width,device=device)
        index = tensor(starts[np.asarray(net)],torch.long)[:,None]+column
        edges[index,0] = (2*pins[:,:1]+column%2).double()
        edges[index,1] = (2*pins.gather(1,visit)+column%2).double()
        edges[index,2:4] = -1.
        edges[index,4] = ids[:,None].double()
        edges[index,5] = delay.gather(1,visit)
        edges[index,6] = resistance.gather(1,visit)
    return edges,caps


def cell_graph(inst, bindings, arcs, constraints, device):
    groups = defaultdict(list)
    for index,(name,pins) in enumerate(bindings.items()):
        groups[inst[name][0],tuple(sorted(pins))].append((index,pins))
    counts = np.zeros(len(bindings),dtype=np.int64)
    prepared,checks = [],[]
    for (master,names),items in groups.items():
        cols = {p:i for i,p in enumerate(names)}
        templates = [(cols[a],cols[b],fr,to,dt,st) for a,b,fr,to,dt,st in arcs[master]
                     if a in cols and b in cols]
        indices = np.array([i for i,_ in items])
        counts[indices] = len(templates)
        pins = np.array([[p[name] for name in names] for _,p in items],dtype=np.int64)
        if templates:
            prepared.append((indices,pins,templates))
        for a,b,fr,to,kind,tid in constraints[master]:
            if a in cols and b in cols:
                data = 2*pins[:,cols[b],0]+to
                clock = 2*pins[:,cols[a],0]+fr
                checks.extend(zip([kind]*len(items),data.tolist(),clock.tolist(),[tid]*len(items)))
    offsets = np.cumsum(np.r_[0,counts[:-1]])
    edges = torch.zeros((int(counts.sum()),7),device=device,dtype=torch.float64)
    for ids,pins,templates in prepared:
        pins = torch.as_tensor(pins,device=device)
        a,b,fr,to,dt,st = torch.tensor(templates,device=device).T
        index = torch.as_tensor(offsets[ids],device=device)[:,None]+torch.arange(len(a),device=device)
        for col,value in enumerate((2*pins[:,a,0]+fr,2*pins[:,b,0]+to,dt,st,pins[:,b,1])):
            edges[index,col] = value.double()
    return edges,checks


def graph_levels(edges, pins):
    src,dst = (edges[:,:2].long()//2).T
    # A fanout CSR visits each RF arc once, including parallel conditional arcs.
    order = src.argsort()
    targets = dst[order]
    degree = torch.bincount(src,minlength=pins)
    start = degree.cumsum(0)-degree
    remaining = torch.bincount(dst,minlength=pins)
    frontier = (remaining==0).nonzero().flatten()
    levels = torch.full_like(remaining,-1)
    depth = 0
    while frontier.numel():
        levels[frontier] = depth
        sizes = degree[frontier]
        owners = torch.repeat_interleave(frontier,sizes)
        if not owners.numel():
            break
        offsets = torch.repeat_interleave(sizes.cumsum(0)-sizes,sizes,output_size=owners.numel())
        outgoing = targets[start[owners]+torch.arange(owners.numel(),device=edges.device)-offsets]
        touched,counts = outgoing.unique(return_counts=True)
        remaining[touched] -= counts
        frontier = touched[remaining[touched]==0]
        depth += 1
    if (levels<0).any().item():
        raise ValueError('Combinational cycle in timing graph')
    return levels.cpu().numpy()
