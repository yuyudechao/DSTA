"""Level-parallel, differentiable STA on the independently built graph."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from threading import get_ident
from time import perf_counter

import numpy as np
import torch

from .graph_sta import TableBank


def indices(values, device="cpu"):
    return torch.as_tensor(np.asarray(values), dtype=torch.long,device=device)


def clock_paths(graph,root,device):
    """Root-to-leaf RF paths for the single-domain clock tree, row zero for I/O."""
    n = 2*len(graph.names)
    parent = np.full(n,-1,dtype=np.int64)
    src,dst = graph.src[~graph.launch],graph.dst[~graph.launch]
    parent[dst] = src
    # Reconvergent/ambiguous clock branches cannot be certified as common.
    parent[dst[parent[dst]!=src]] = -1
    ids = np.zeros(n,dtype=np.int64)
    paths = [[]]
    for leaf in sorted({c for _,_,c,_ in graph.checks}):
        chain = [leaf]
        while chain[-1]!=root and parent[chain[-1]]>=0:
            chain.append(parent[chain[-1]])
        if chain[-1]==root:
            ids[leaf] = len(paths)
            paths.append(chain[::-1])
    matrix = np.full((len(paths),max(1,max(map(len,paths)))),-1,dtype=np.int64)
    for i,path in enumerate(paths):
        matrix[i,:len(path)] = path
    # -1 marks a real launch with no unique clock ancestry.
    ids[graph.src[graph.launch & (ids[graph.src]==0)]] = -1
    return ids,indices(matrix,device)


@dataclass
class Tile:
    edges: torch.Tensor
    nodes: torch.Tensor
    src: torch.Tensor
    slot: torch.Tensor
    cells: torch.Tensor
    delay: torch.Tensor
    transition: torch.Tensor
    net: torch.Tensor
    wire: torch.Tensor
    resistance: torch.Tensor
    delay_group: torch.Tensor
    launch: torch.Tensor

    @classmethod
    def build(cls, graph, edges, clock_ids):
        # Each destination belongs to exactly one tile; its fanin stays together.
        nodes, slot = np.unique(graph.dst[edges], return_inverse=True)
        cells = np.flatnonzero(graph.dt[edges] >= 0)
        ce = edges[cells]
        return cls(indices(edges), indices(nodes), indices(graph.src[edges]), indices(slot), indices(cells),
                   indices(graph.dt[ce]), indices(graph.st[ce]), indices(graph.net[edges]),
                   torch.tensor(graph.wire[edges]), torch.tensor(graph.wire_r[edges]),
                   indices(2*(graph.dt[edges]>=0) + graph.dst[edges]%2),
                   indices(np.where(graph.launch[edges],clock_ids[graph.src[edges]],0)))

    def propagate(self, bank, arrival, slew, cap, port_cap, arc_shift, late, grad, origins, extra, signed_cell, planned, coeff, sample=False, gathered=None):
        with torch.set_grad_enabled(grad):
            source_at, source_slew = ((arrival[self.src], slew[self.src]) if gathered is None else gathered[:2])
            wire_delay = self.wire + self.resistance*port_cap[self.net]
            delay = wire_delay
            transition = torch.sqrt(source_slew.square() + (2.2*wire_delay).square() + 1.e-20)
            if len(self.cells):
                x,y = source_slew[self.cells], cap[self.delay_group[self.cells]%2,self.net[self.cells]]
                delay = delay.index_copy(0,self.cells,bank.value(self.delay,x,y))
                transition = transition.index_copy(0,self.cells,bank.value(self.transition,x,y))
            valid = source_at.isfinite()
            reachable = valid.any(dim=1) if valid.ndim==2 else valid
            sl = self.reduce(transition.masked_fill(~reachable, -torch.inf if late else torch.inf), late)
            if sample:
                return delay.masked_fill(~reachable,torch.nan),sl
            if coeff is not None:
                (a,b),(c,d) = coeff
                corrected = a*delay+b
                delay = (torch.where(self.delay_group>=2,corrected,corrected.clamp_min(0.))
                         if signed_cell else corrected.clamp_min(0.))
                sl = torch.where(sl.isfinite(), (c*torch.where(sl.isfinite(),sl,0.)+d).clamp_min(0.), sl)
            if arc_shift is not None:
                delay = delay + arc_shift[self.edges]
            if source_at.ndim==2:
                # Third tag measures register-launched paths from the local clock pin.
                no_latency = torch.where((self.launch!=0) & valid[:,2],0.,source_at[:,2])
                source_at = torch.stack((source_at[:,0],source_at[:,1],no_latency),dim=1)
                delay = delay[:,None]
            candidates = source_at+delay
            arrival_out = self.reduce(candidates,late)
            values = candidates[:,0] if candidates.ndim==2 else candidates
            best = arrival_out[:,0] if candidates.ndim==2 else arrival_out
            if extra is not None:
                physical_delay = delay[:,0] if delay.ndim==2 else delay
                other = (extra[self.src] if gathered is None else gathered[2])+physical_delay[:,None]
                other = other.masked_fill(self.launch[:,None]!=0,-torch.inf if late else torch.inf)
                times = torch.cat((values[:,None],other),1)
                labels = origins[self.src]
                first = torch.where(self.launch!=0,self.launch.clamp_min(0),labels[:,0])
                labels = torch.cat((first[:,None],labels[:,1:]),1)
                selected,tags = self.select_launches(times,labels,late,planned[self.nodes] if planned is not None else None)
                physical = selected[:,0]
                arrival_out = (torch.cat((physical[:,None],arrival_out[:,1:]),1)
                               if arrival_out.ndim==2 else physical)
                return arrival_out,sl,tags,selected[:,1:],get_ident()
            with torch.no_grad():
                rank = torch.arange(len(values),device=values.device)
                winner = rank.new_full((len(best),),len(values)).scatter_reduce_(
                    0,self.slot,torch.where(values==best[self.slot],rank,len(values)),reduce="amin")
                parent = torch.where(self.launch!=0,self.launch.clamp_min(0),origins[self.src])
                origin_out = torch.where(best.isfinite(),parent[winner.clamp_max(len(values)-1)],0)
            return arrival_out,sl,origin_out,None,get_ident()

    def select_launches(self,times,labels,late,kept=None):
        width = times.shape[1]
        if kept is not None:
            # The fused forward selected the clock labels. Recompute arrivals
            # with autograd and reduce *all* paths for each retained clock so
            # tied paths share the subgradient. The last bin collects discards.
            with torch.no_grad():
                matches = labels[:,:,None]==kept[self.slot,None,:]
                found,rank = matches.to(torch.uint8).max(dim=2)
                bins = self.slot[:,None]*(width+1)+torch.where(found.bool(),rank,width)
            rows = times.new_full((len(kept)*(width+1),),-torch.inf if late else torch.inf)
            selected = rows.scatter_reduce_(0,bins.flatten(),times.flatten(),reduce='amax' if late else 'amin',
                                            include_self=False).view(-1,width+1)[:,:width]
            return selected,kept
        slot = self.slot[:,None].expand_as(labels).reshape(-1)
        times,labels = times.flatten(),labels.flatten()
        identity = -torch.inf if late else torch.inf
        count = len(self.nodes)
        selected,tags = [],[]
        remaining = times.isfinite()
        # Select distinct launch clocks, preserving tied-arrival gradients within
        # the selected clock. The discrete choice of clock has no gradient.
        for _ in range(width):
            with torch.no_grad():
                best = times.new_full((count,),identity).scatter_reduce_(
                    0,slot,times.masked_fill(~remaining,identity),reduce='amax' if late else 'amin')
                matched = remaining & (times==best[slot])
                sentinel = torch.iinfo(labels.dtype).max
                origin = labels.new_full((count,),sentinel).scatter_reduce_(
                    0,slot,labels.masked_fill(~matched,sentinel),reduce='amin')
                take = remaining & (labels==origin[slot])
                remaining = remaining & ~take
            value = times.new_full((count,),identity).scatter_reduce_(
                0,slot,times.masked_fill(~take,identity),reduce='amax' if late else 'amin',include_self=False)
            selected.append(value)
            tags.append(torch.where(best.isfinite(),origin,0))
        return torch.stack(selected,1),torch.stack(tags,1)

    def reduce(self, value, late):
        identity = -torch.inf if late else torch.inf
        slot = self.slot if value.ndim==1 else self.slot[:,None].expand_as(value)
        return value.new_full((len(self.nodes),*value.shape[1:]),identity).scatter_reduce(
            0,slot,value,reduce='amax' if late else 'amin',include_self=False)


class DesignTimer:
    def __init__(self, graph, workers, device="cpu", inference_only=False):
        self.device = torch.device(device)
        self.gpu = self.device.type=="cuda"
        self.g, self.workers = graph, workers
        # Tiles call PyTorch from independent CPU threads. Avoid nested OpenMP teams.
        torch.set_num_threads(1)
        self.bank = TableBank(graph.tables,device=self.device)
        # The snapshot ctypes operator has no autograd binding.
        self.bank.fused = False
        self.clock_id = 2*graph.inputs[graph.sdc.clock]
        self.clock_ids,self.clock_paths = clock_paths(graph,self.clock_id,self.device)
        self.cuda_layers = None
        if self.gpu:
            from . import design_cuda
            if design_cuda.BINARY.is_file():
                self.cuda_layers = design_cuda.pack(self)
        self.layers = []
        self.level_ids = np.unique(graph.level[graph.dst//2]).tolist()
        if not inference_only or self.cuda_layers is None:
            self.prepare_layers()
        pins = {data//2 for _,data,_,_ in graph.checks} | set(graph.outputs.values())
        self.endpoint_ids = [2*i+rf for i in sorted(pins) for rf in (0,1)]
        self.keys = [(graph.names[node//2],node%2) for node in self.endpoint_ids]
        self.port_mask = torch.bincount(indices(graph.output_nets), minlength=len(graph.net_names)).to(torch.float64)
        self.port_mask = self.port_mask.to(self.device)
        self.base_cap = torch.as_tensor(graph.cap,device=self.device)
        self.cap_delta = torch.as_tensor(graph.cap_delta,device=self.device)
        self.data_inputs = indices([2*pin+rf for port,pin in graph.inputs.items()
                                    if port!=graph.sdc.clock for rf in (0,1)],self.device)
        self.pos = indices([2*i+rf for i in graph.outputs.values() for rf in (0,1)],self.device)
        self.selected = indices(self.endpoint_ids,self.device)
        self.check_indices = {}
        for check in ('setup','hold'):
            rows = [(ep,clk,tab) for kind,ep,clk,tab in graph.checks if kind==check]
            self.check_indices[check] = tuple(indices(col,self.device) for col in (zip(*rows) if rows else ([],[],[])))
        self.capture_ids = {k:indices(self.clock_ids[clocks.cpu().numpy()].clip(min=0),self.device)
                            for k,(_,clocks,_) in self.check_indices.items()}
        self.threads_seen = set()

    def prepare_layers(self):
        graph,workers = self.g,self.workers
        dst_level = graph.level[graph.dst//2]
        order = np.lexsort((graph.dst,dst_level))
        self.level_ids,first = np.unique(dst_level[order],return_index=True)
        self.level_ids = self.level_ids.tolist()
        self.layers = []
        for edges in np.split(order,first[1:]):
            starts = np.r_[0,np.flatnonzero(np.diff(graph.dst[edges]))+1,len(edges)]
            count = min(workers, max(1, (len(edges)+2047)//2048),len(starts)-1)
            if self.gpu:
                count = 1
            cuts = starts[np.linspace(0,len(starts)-1,count+1,dtype=int)]
            tiles = [Tile.build(graph,edges[a:b],self.clock_ids) for a,b in zip(cuts,cuts[1:])]
            if self.gpu:
                for tile in tiles:
                    for prop in fields(tile):
                        setattr(tile,prop.name,getattr(tile,prop.name).to(self.device))
            self.layers.append((torch.cat([tile.nodes for tile in tiles]),tiles))

    def initial(self,late,cap,input_slew):
        g = self.g
        arrival = cap.new_full((2*len(g.names),), -torch.inf if late else torch.inf)
        slew = torch.zeros_like(arrival)
        budgets = bool(g.sdc.max_delays)
        if budgets and late:
            # Columns track clock/register, primary input, and register excluding launch latency.
            arrival = arrival[:,None].expand(-1,3).clone()
        if budgets and late:
            arrival[self.clock_id,0] = arrival[self.clock_id,2] = 0.
            arrival[self.data_inputs,1] = 0.
            slew[self.data_inputs] = input_slew
        else:
            arrival[self.clock_id] = 0.
            if not budgets:
                arrival[self.data_inputs] = g.sdc.input_arrival
                slew[self.data_inputs] = input_slew
        return arrival,slew

    def forward(self, pool, late, cap, ext, arc_shift, grad, input_slew, model, fit, width, planned=None):
        arrival,slew = self.initial(late,cap,input_slew)
        if planned is None:
            origins = torch.zeros(len(slew) if width==1 else (len(slew),width),dtype=torch.long,device=self.device)
        else:
            origins = planned
            origins[self.clock_id] = 0
            origins[self.data_inputs] = 0
        extra = None if width==1 else slew.new_full((len(slew),width-1),-torch.inf if late else torch.inf)
        arena = None
        if grad and self.gpu:
            from .level_adjoint import LevelArena
            arena = LevelArena(arrival, slew, extra)
        for level,(nodes,tiles) in zip(self.level_ids,self.layers):
            key = f'{"max" if late else "min"}/{level}' if model is not None else None
            args = self.bank, arrival, slew, cap, ext, arc_shift, late, grad, origins, extra, model is not None and model.local, planned
            def dispatch(sample):
                def parameters(tile):
                    return model.coefficients[key,id(tile)] if model is not None and not sample else None
                if len(tiles)==1:
                    gathered = arena.gather(tiles[0].src) if arena is not None else None
                    return [tiles[0].propagate(*args,parameters(tiles[0]),sample,gathered)]
                jobs = [pool.submit(tile.propagate,*args,parameters(tile),sample) for tile in tiles]
                return [job.result() for job in jobs]
            if fit is not None:
                samples = dispatch(True)
                model.fit(key,tiles,samples,fit,int(not late))
                if model.local:
                    model.fit_local(key,tiles,samples,fit,int(not late))
                model.bind(key,tiles)
            outputs = dispatch(False)
            ats, sls, tags, alternatives, tids = zip(*outputs)
            if planned is None:
                origins.index_copy_(0,nodes,tags[0] if len(tags)==1 else torch.cat(tags))
            if len(tiles) > 1:
                self.threads_seen.update(tids)
            level_arrival = ats[0] if len(ats)==1 else torch.cat(ats)
            if fit is not None:
                model.fit_arrival(key,nodes,level_arrival,fit,int(not late))
            if model is not None:
                level_arrival = model.correct_arrival(key,level_arrival)
            if extra is not None:
                others = alternatives[0] if len(alternatives)==1 else torch.cat(alternatives)
                if model is not None:
                    others = model.correct_arrival(key,others)
                if arena is None:
                    extra = extra.index_copy(0,nodes,others) if grad else extra.index_copy_(0,nodes,others)
            transitions = sls[0] if len(sls)==1 else torch.cat(sls)
            transitions = torch.where(transitions.isfinite(),transitions,0.)
            if arena is not None:
                arena.write(nodes, level_arrival, transitions, *((others,) if extra is not None else ()))
            elif grad:
                arrival = arrival.index_copy(0,nodes,level_arrival)
                slew = slew.index_copy(0,nodes,transitions)
            else:
                arrival.index_copy_(0,nodes,level_arrival)
                slew.index_copy_(0,nodes,transitions)
        if arena is not None:
            values = arena.finish()
            arrival, slew = values[:2]
            extra = values[2] if len(values)>2 else None
        return arrival,slew,origins,extra

    def clock_credit(self, check, origins, at, ck):
        ids = self.check_indices[check][0]
        paths = self.clock_paths[origins[ids]]
        capture = self.clock_paths[self.capture_ids[check]]
        if paths.ndim==3:
            capture = capture[:,None,:]
        count = ((paths==capture) & (paths>=0)).sum(-1)
        common = paths.gather(-1,(count-1).clamp_min(0).unsqueeze(-1)).squeeze(-1)
        # Use the finite primary clock for paths with no certified common pin.
        common = torch.where(count>0,common,self.clock_id)
        a = at[common,0] if at.ndim==2 else at[common]
        b = ck[common,0] if ck.ndim==2 else ck[common]
        return torch.where(count>0,(a-b).abs(),0.)

    def endpoint_slack(self, check, data, capture, crpr_enabled=True):
        g, sdc = self.g, self.g.sdc
        at, slew, origins, extra = data
        ck, cslew = capture[:2]
        late = check == 'setup'
        ids,clocks,tids = self.check_indices[check]
        if extra is not None and self.cuda_layers is not None and not torch.is_grad_enabled() and crpr_enabled:
            from .design_cuda import choose_launch
            adjusted = choose_launch(self,check,origins,at,ck,extra)
        else:
            crpr = self.clock_credit(check,origins,at,ck) if crpr_enabled else 0.
            first = at[ids,0] if at.ndim==2 else at[ids]
            if extra is not None:
                candidates = torch.cat((first[:,None],extra[ids]),dim=1)
                adjusted = ((candidates-crpr).amax(1) if late else (candidates+crpr).amin(1))
            else:
                adjusted = first-crpr if late else first+crpr
        margin = self.bank(tids,slew[ids],cslew[clocks],signed=True)[0]
        if sdc.max_delays:
            budgets = sdc.max_delays
            pos = self.pos
            if late:
                reg = torch.minimum(ck[clocks]+sdc.period-adjusted-sdc.uncertainty[check],
                                    budgets['DATA_INPUTS','REGISTERS']-at[ids,1]) - margin
                po = torch.minimum(budgets['REGISTERS','OUTPUTS']-at[pos,2],
                                   budgets['DATA_INPUTS','OUTPUTS']-at[pos,1])
            else:
                reg = adjusted-ck[clocks,0]-margin-sdc.uncertainty[check]
                po = at.new_full(pos.shape,torch.inf)
            all_slack = at.new_full((2*len(g.names),),torch.inf).scatter_reduce(
                0,torch.cat((ids,pos)),torch.cat((reg,po)),reduce='amin',include_self=False)
            return all_slack[self.selected]
        diff = ck[clocks] + sdc.period - adjusted if late else adjusted - ck[clocks]
        reg = diff - margin - sdc.uncertainty[check]
        pos = self.pos
        req = sdc.output_clock - sdc.output_delay
        po = (req+sdc.period-at[pos] if late else at[pos]-req) - sdc.uncertainty[check]
        rf_ids = torch.cat([ids,pos])
        values = torch.cat([reg,po])
        if not values.isfinite().all():
            raise ValueError(f'Unreachable endpoint or capture clock for {check}')
        all_slack = at.new_full(at.shape,torch.inf).scatter_reduce(0,rf_ids,values,reduce='amin',include_self=False)
        selected = all_slack[self.selected]
        if not selected.isfinite().all():
            raise ValueError(f'Missing {check} timing check for a functional endpoint')
        return selected

    def evaluate(self, *, loads=None, edge_delays=None, output_load=0., input_slew=0., offsets=None, objective=None, model=None, fit=None, crpr=True, candidates=4):
        """Gradients are with respect to a lumped load increment (fF) on each driver."""
        if self.gpu:
            torch.cuda.synchronize(self.device)
        start = perf_counter()
        if objective not in (None, 'tns', 'wns') or not np.isfinite(input_slew) or input_slew < 0:
            raise ValueError('Invalid objective or input slew')
        if fit is not None and (model is None or objective is not None):
            raise ValueError('Fit a layer model at the nominal point without gradients')
        if candidates not in (1,2,4,8):
            raise ValueError('Launch candidate count must be 1, 2, 4 or 8')
        grad = objective is not None
        with torch.set_grad_enabled(grad), ThreadPoolExecutor(max_workers=self.workers) as pool:
            ext = self.port_mask*output_load
            inc = torch.zeros_like(ext)
            for net, value in (loads or {}).items():
                inc[self.g.net_names.index(net)] += value
            arc_shift = None
            if grad or edge_delays:
                arc_shift = ext.new_zeros(len(self.g.src))
                for edge, delta in (edge_delays or {}).items():
                    if not 0 <= edge < len(arc_shift) or not np.isfinite(delta):
                        raise ValueError(f'Invalid RF arc perturbation {edge}: {delta}')
                    arc_shift[edge] += delta
                arc_shift.requires_grad_(grad)
            inc.requires_grad_(grad)
            legacy = getattr(offsets,'legacy_physics',False) or getattr(model,'legacy_physics',False)
            width = getattr(offsets,"candidates",candidates) if crpr and not legacy and len(self.clock_paths)>1 else 1
            lumped = self.base_cap + ext + inc
            caps = (lumped.expand(4,-1).contiguous() if legacy else lumped+self.cap_delta).reshape(2,2,-1)
            if not caps.isfinite().all() or (caps < 0.).any() or not np.isfinite(output_load) or output_load < 0:
                raise ValueError('Invalid output/driver capacitance')
            self.threads_seen.clear()
            fused = self.cuda_layers is not None and not grad and fit is None
            if fused:
                from .design_cuda import sweep
                late,early = sweep(self,caps,ext,arc_shift,input_slew,model,width)
            else:
                if not self.layers:
                    self.prepare_layers()
                    if model is not None and fit is None:
                        model.validate(self)
                late_plan = early_plan = None
                if grad and width>1 and self.cuda_layers is not None:
                    from .design_cuda import sweep
                    with torch.no_grad():
                        planned_late,planned_early = sweep(self,caps,ext,arc_shift,input_slew,model,width)
                        late_plan,early_plan = planned_late[2],planned_early[2]
                        del planned_late,planned_early
                late = self.forward(pool,True,caps[0],ext,arc_shift,grad,input_slew,model,fit,width,late_plan)
                early = self.forward(pool,False,caps[1],ext,arc_shift,grad,input_slew,model,fit,width,early_plan)
            result, derivatives = {}, {}
            for check,data,capture in [('setup',late,early),('hold',early,late)]:
                slack = self.endpoint_slack(check,data,capture,crpr_enabled=crpr and not legacy)
                if offsets is not None:
                    slack = slack + slack.new_tensor(offsets[check])
                result[check] = slack.detach().cpu().numpy().copy()
                if grad:
                    worst = slack.reshape(-1,2).amin(dim=1).clamp_max(0.)
                    metric = worst.sum() if objective=='tns' else worst.amin()
                    dl, da = torch.autograd.grad(metric,(inc,arc_shift),retain_graph=check=='setup')
                    derivatives[check+'_dload'] = dl.detach().cpu().numpy().copy()
                    derivatives[check+'_ddelay'] = da.detach().cpu().numpy().copy()
        if self.gpu:
            torch.cuda.synchronize(self.device)
        stats = dict(device=str(self.device), launch_candidates=width, kernel="cuda_fused" if fused else "torch",
                     propagate_and_gradient_seconds=perf_counter()-start,
                     propagation_threads_used=None if self.gpu else max(1,len(self.threads_seen)))
        if grad:
            stats['gradient_model'] = 'hard_objective_torch_lumped_rc'
            stats['load_gradient_parameter'] = 'lumped_driver_capacitance_ff'
        if fused:
            stats.update(cuda_sweep_launches=len(self.level_ids), cuda_threads_per_block=128)
        return result, derivatives, stats
