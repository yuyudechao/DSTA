"""Build the RF graph and placement RC from the DEF signal netlist and Liberty."""
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import hashlib
import os
from time import perf_counter

import numpy as np

from .design_files import files
from . import design_cache
from .design_signature import input_signature
from .design_inputs import read_inputs, read_rc, read_sdc, warm_cuda


def _net_block(items):
    """Root a rectilinear Manhattan MST at each driver and accumulate Elmore RC."""
    edges, caps = [], []
    for net, pins, xy, loads, (r, c), outputs in items:
        n = len(pins)
        x, y = np.asarray(xy).T
        parent = np.zeros(n, dtype=int)
        used = np.zeros(n, dtype=bool)
        used[0] = True
        best = abs(x-x[0]) + abs(y-y[0])
        order, length = [], np.zeros(n)
        for _ in range(1,n):
            i = int(np.argmin(np.where(used, np.inf, best)))
            order.append(i)
            length[i] = best[i]
            used[i] = True
            dist = abs(x-x[i]) + abs(y-y[i])
            update = (~used) & (dist < best)
            best[update], parent[update] = dist[update], i
        cap = np.asarray(loads).copy()
        output_count = np.asarray(outputs, dtype=int)
        for i in reversed(order):
            output_count[parent[i]] += output_count[i]
            cap[parent[i]] += cap[i] + c*length[i]
        caps.append((net, cap[0]))
        delay, resistance = np.zeros(n), np.zeros(n)
        for i in order:
            p = parent[i]
            delay[i] = delay[p] + r*length[i]*(cap[i] + .5*c*length[i])
            resistance[i] = resistance[p] + r*length[i]*output_count[i]/max(1,output_count[0])
            for rf in (0,1):
                edges.append((2*pins[0]+rf, 2*pins[i]+rf, -1, -1, net, delay[i],
                              resistance[i]))
    return edges, caps, os.getpid()


def _cell_block(items):
    edges, checks = [], []
    for ports, arcs, constraints in items:
        for a,b,fr,to,delay,transition in arcs:
            if a in ports and b in ports:
                edges.append((2*ports[a][0]+fr, 2*ports[b][0]+to, delay, transition, ports[b][1], 0., 0.))
        for a,b,fr,to,kind,tid in constraints:
            if a in ports and b in ports:
                checks.append((kind,2*ports[b][0]+to,2*ports[a][0]+fr,tid))
    return edges, checks, os.getpid()


def blocks(items, count=256):
    return (items[i:i+count] for i in range(0,len(items),count))


def levels(n, src, dst):
    pairs = np.unique(np.stack((src//2, dst//2), axis=1), axis=0)
    out = [[] for _ in range(n)]
    remaining = np.bincount(pairs[:,1], minlength=n)
    for a,b in pairs:
        out[a].append(b)
    queue = deque(np.flatnonzero(remaining == 0))
    lev = np.zeros(n, dtype=int)
    while queue:
        a = queue.popleft()
        for b in out[a]:
            lev[b] = max(lev[b], lev[a]+1)
            remaining[b] -= 1
            if remaining[b] == 0:
                queue.append(b)
    if np.any(remaining):
        raise ValueError(f'Combinational cycle affects {np.count_nonzero(remaining)} pins')
    return lev


class DesignGraph:
    def __init__(self, design, scene, workers, device="cpu", cache_dir=None):
        start = perf_counter()
        if workers < 1:
            raise ValueError('workers must be positive')
        netlist,sdc,rc,lefs,libs,platform = files(design,scene)
        if not libs or not lefs:
            raise ValueError(f'Missing LEF/Liberty for {scene} under {platform}')
        self.signature = input_signature(netlist,sdc,rc,lefs,libs,platform/"util")
        self.scene = scene
        self.reference_ids = (hashlib.sha256(netlist.read_bytes()).hexdigest(), hashlib.sha256(sdc.read_bytes()).hexdigest())
        self.sdc = read_sdc(sdc,platform)
        if (len(self.sdc.domains)>1 or self.sdc.case_pins or self.sdc.false_from or self.sdc.false_to
                or self.sdc.case_ports or self.sdc.no_input_hold or self.sdc.no_macro_hold or self.sdc.gating_edges
                or self.sdc.input_overrides or self.sdc.input_slew or self.sdc.output_load):
            raise ValueError('These SDC constraints require the native CUDA inference backend. '
                             'Build it using python -m dsta.design_cuda and use the default design analysis.')
        cache = Path(cache_dir)/f'v2-{self.signature}.npz' if cache_dir is not None else None
        if cache is not None and cache.is_file():
            from zipfile import BadZipFile
            try:
                if str(device).startswith('cuda'):
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        ready = pool.submit(warm_cuda,device)
                        counts = design_cache.restore(cache,self)
                        ready.result()
                else:
                    counts = design_cache.restore(cache,self)
            except (OSError,EOFError,ValueError,IndexError,KeyError,BadZipFile):
                pass
            else:
                self.input_seconds = perf_counter()-start
                self.stats = dict(**counts,cache_hit=True,read_seconds=self.input_seconds,
                                  build_seconds=0.,graph_workers_used=0,graph_device='cache')
                return
        inst,ports,nets,geom,pins,types,groups = read_inputs(netlist,lefs,libs,workers,device)
        wire_rc = read_rc(rc,platform,scene)
        self.tables, arcs, constraints = [], defaultdict(list), defaultdict(list)
        def add(table):
            self.tables.append(table)
            return len(self.tables)-1
        for key, group in groups.items():
            master, a,b,role,_ = key
            typ,sense = types[key]
            if typ in ('falling_edge','hold_falling','setup_falling'):
                raise ValueError(f'Falling-edge registers are outside the supported clock domain: {master}')
            for to,suffix in enumerate(('rise','fall')):
                if role in ('setup','hold','recovery','removal') and suffix+'_constraint' in group:
                    constraints[master].append((a,b,int(typ.endswith('falling')),to,{'recovery':'setup','removal':'hold'}.get(role,role),add(group[suffix+'_constraint'])))
                elif role in ('Reg Clk to Q','combinational') and 'cell_'+suffix in group:
                    dt, st = add(group['cell_'+suffix]), add(group[suffix+'_transition'])
                    if role=='Reg Clk to Q':
                        inputs = [int(typ=='falling_edge')]
                    else:
                        inputs = {'positive_unate':[to], 'negative_unate':[1-to], 'non_unate':[0,1]}[sense]
                    arcs[master].extend((a,b,fr,to,dt,st) for fr in inputs)
        self.net_names = list(nets)
        self.names, self.inputs, self.outputs, self.output_nets = [], {}, {}, []
        bindings, jobs, seen = defaultdict(dict), [], set()
        self.cap_delta = np.zeros((4,len(nets)))
        for net, (name, (connections, clock)) in enumerate(nets.items()):
            drivers, receivers, pin_deltas = [], [], []
            for owner,pin in connections:
                i = len(self.names)
                if owner=='PIN':
                    direction,x,y = ports[pin]
                    if direction not in ('INPUT','OUTPUT'):
                        raise ValueError(f'Unsupported port direction: {pin} {direction}')
                    driver = direction=='INPUT'
                    (self.inputs if driver else self.outputs)[pin] = i
                    if not driver:
                        self.output_nets.append(net)
                    fullname, cap = pin, 0.
                else:
                    master, px,py,orient = inst[owner]
                    x,y,w,h = geom[master,pin]
                    if orient not in ('N','S','FN','FS'):
                        raise ValueError(f'Unsupported placement orientation {orient}')
                    x = px + (w-x if orient in ('FN','S') else x)
                    y = py + (h-y if orient in ('FS','S') else y)
                    direction, cap, delta = pins[master,pin]
                    if direction!='output':
                        pin_deltas.append(delta)
                    driver = direction=='output'
                    bindings[owner][pin] = (i,net)
                    fullname = owner+'/'+pin
                if fullname in seen:
                    raise ValueError(f'Duplicate physical pin {fullname}')
                self.names.append(fullname)
                seen.add(fullname)
                (drivers if driver else receivers).append((i,(x,y),0. if driver else cap,owner=='PIN' and not driver))
            if len(drivers)!=1:
                raise ValueError(f'{name} has {len(drivers)} drivers')
            if pin_deltas:
                self.cap_delta[:,net] = tuple(map(sum,zip(*pin_deltas)))
            ids,xy,cap,po = zip(*(drivers+receivers))
            jobs.append((net,ids,xy,cap,wire_rc['clock' if clock else 'signal'],po))
        self.input_seconds = perf_counter()-start
        start = perf_counter()
        pids = set()
        if str(device).startswith('cuda'):
            import torch
            from .design_parallel import wire_graph,cell_graph,graph_levels
            from . import design_cuda
            wire,caps = (design_cuda.wire_graph if design_cuda.BINARY.is_file() else wire_graph)(jobs,device)
            cells,checks = cell_graph(inst,bindings,arcs,constraints,device)
            packed = torch.cat((wire,cells))
            self.level = graph_levels(packed,len(self.names))
            data,self.cap = packed.cpu().numpy(),caps.cpu().numpy()
            del packed,wire,cells
        else:
            edges, checks = [], []
            self.cap = np.zeros(len(nets))
            cell_jobs = [(binding,arcs[inst[i][0]],constraints[inst[i][0]]) for i,binding in bindings.items()]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for e,c,pid in pool.map(_net_block,blocks(jobs)):
                    edges.extend(e)
                    for i,cap in c:
                        self.cap[i]=cap
                    pids.add(pid)
                for e,c,pid in pool.map(_cell_block,blocks(cell_jobs)):
                    edges.extend(e)
                    checks.extend(c)
                    pids.add(pid)
            data = np.asarray(edges)
        self.checks = checks
        self.src,self.dst,self.dt,self.st,self.net = data[:,:5].astype(np.int64).T
        self.wire,self.wire_r = data[:,5:].T
        clock_pins = np.unique([clk for _,_,clk,_ in checks])
        self.launch = (self.dt>=0) & np.isin(self.src,clock_pins)
        if not str(device).startswith("cuda"):
            self.level = levels(len(self.names), self.src, self.dst)
        self.stats = dict(instances=len(bindings), nets=len(nets), pins=len(self.names), rf_arcs=len(data),cache_hit=False,graph_device=str(device),
                          levels=int(self.level.max())+1, graph_workers_used=len(pids),
                          read_seconds=self.input_seconds, build_seconds=perf_counter()-start)
        if cache is not None:
            design_cache.save(cache,self)
