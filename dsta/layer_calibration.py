"""Fit local affine delay/slew models from named observations on the nominal design."""
import hashlib
import gzip
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch


def affine(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if not x.size:
        return [1., 0., 0]
    dx, dy = x-x.mean(), y-y.mean()
    variance = dx @ dx
    slope = max(0., float((dx @ dy)/variance)) if variance > 1e-10*len(x) else 1.
    return [slope, float(y.mean()-slope*x.mean()), int(len(x))]


class Observations:
    def __init__(self, path, graph):
        pins = {p:i for i,p in enumerate(graph.names)}
        # Reduce parallel conditional alternatives of one RF pin pair exactly
        # as the max/min timing recurrence does for their shared source arrival.
        stride = 2*len(pins)
        keys = graph.src*stride + graph.dst
        unique,self.groups = np.unique(keys,return_inverse=True)
        edges = dict(zip(unique,range(len(unique))))
        observed = np.full((2,len(unique)),np.nan)
        self.slews = np.full((2,stride),np.nan)
        self.arrivals = np.full((2,stride),np.nan)
        mapping = []
        with gzip.open(path,'rt') as stream:
            if stream.readline().rstrip().split('\t') != ['DSTA_LOCAL_3',graph.scene,graph.signature]:
                raise ValueError('Local reference design, scene, library or constraints mismatch')
            for line in stream:
                row = line.rstrip('\n').split('\t')
                if row[0]=='P':
                    node = pins.get(row[1],-1)
                    mapping.append(node)
                    if node>=0:
                        values = [float(v) if v not in ('INF','-INF','') else np.nan for v in row[2:]]
                        self.slews[:,2*node:2*node+2] = np.reshape(values[:4],(2,2))
                        arrivals = np.reshape(values[4:],(2,2))
                        self.arrivals[:,2*node:2*node+2] = np.where(abs(arrivals)<1e15,arrivals,np.nan)
                elif row[0]=='E':
                    src,dst = int(row[1]),int(row[2])
                    i,j = mapping[src//2],mapping[dst//2]
                    edge = edges.get((2*i+src%2)*stride + 2*j+dst%2) if i>=0 and j>=0 else None
                    if edge is not None:
                        hi,lo = float(row[3]),float(row[4])
                        observed[0,edge] = np.fmax(observed[0,edge],hi)
                        observed[1,edge] = np.fmin(observed[1,edge],lo)
                else:
                    raise ValueError(f'Unknown observation type {row[0]}')
        self.delays = observed[:,self.groups]
        if not np.isfinite(self.delays).any() or not np.isfinite(self.slews).any():
            raise ValueError('No matching local reference observations')


class LayerCalibration:
    def __init__(self, graph, rows=None, local=False):
        self.legacy_physics = False
        self.local = local
        self.local_sizes = len(graph.src),2*len(graph.names)
        self.biases = None
        self.cuda_lines = None
        self.signature = graph.signature
        # Clock pins and checked data pins have different arrival distributions.
        # Each group still shares its line across every matching pin in a layer.
        self.arrival_group = np.tile([0,1],len(graph.names))
        for _,data,clock,_ in graph.checks:
            self.arrival_group[data] = 4+data%2
            self.arrival_group[clock] = 2+clock%2
        self.rows = {} if rows is None else rows
        self.coefficients = {}
        self.arrival_coefficients = {}

    def cuda_weights(self,timer):
        if self.cuda_lines is None or self.cuda_lines.device!=timer.bank.z.device:
            rows = [[[line[:2] for name in ('delay','slew','arrival')
                      for line in self.rows[f'{mode}/{level}'][name]]
                     for mode in ('max','min')] for level in timer.level_ids]
            self.cuda_lines = torch.tensor(rows,device=timer.device,dtype=torch.float64)
        return self.cuda_lines.unbind()

    def local_biases(self,device):
        device = torch.device(device)
        if device.type=='cuda' and device.index is None:
            device = torch.device('cuda',torch.cuda.current_device())
        if self.biases is None:
            self.biases = tuple(torch.zeros((n,2),device=device,dtype=torch.float32) for n in self.local_sizes)
        elif self.biases[0].device!=device:
            self.biases = tuple(v.to(device) for v in self.biases)
        return self.biases

    def fit_local(self,key,tiles,samples,ref,mode):
        device = tiles[0].edges.device
        edges = torch.cat([t.edges for t in tiles])
        nodes = torch.cat([t.nodes for t in tiles])
        groups = torch.cat([t.delay_group for t in tiles])
        delay,slew = [torch.cat([row[i] for row in samples]) for i in (0,1)]
        if not hasattr(ref,'local_targets') or ref.local_targets[0].device!=device:
            ref.local_targets = tuple(torch.as_tensor(x,device=device) for x in (ref.groups,ref.delays,ref.slews))
        pair,observed,transitions = ref.local_targets
        distinct,slot = torch.unique(pair[edges],return_inverse=True)
        weights = self.rows[key]
        a,b = torch.as_tensor(weights['delay'],device=device,dtype=delay.dtype)[groups,:2].T
        predicted = a*delay+b
        neutral = torch.inf if mode else -torch.inf
        extremum = delay.new_full((len(distinct),),neutral).scatter_reduce_(
            0,slot,torch.where(predicted.isfinite(),predicted,neutral),reduce='amin' if mode else 'amax')
        db,sb = self.local_biases(device)
        delta = observed[mode,edges]-extremum[slot]
        db[edges,mode] = torch.where(delta.isfinite(),delta,0.).float()
        a,b = torch.as_tensor(weights['slew'],device=device,dtype=slew.dtype)[nodes%2,:2].T
        delta = transitions[mode,nodes]-(a*slew+b)
        sb[nodes,mode] = torch.where(delta.isfinite(),delta,0.).float()

    def device_groups(self,device):
        if getattr(self,'_group_device',None)!=device:
            self._groups = torch.as_tensor(self.arrival_group,device=device)
            self._group_device = device
        return self._groups

    @staticmethod
    def gpu_lines(x,y,group,n):
        valid = x.isfinite() & y.isfinite()
        x,y = torch.where(valid,x,0.),torch.where(valid,y,0.)
        def total(values):
            return x.new_zeros(n).scatter_add_(0,group,values)
        count = total(valid.double())
        mx,my = total(x)/count.clamp_min(1),total(y)/count.clamp_min(1)
        dx = torch.where(valid,x-mx[group],0.)
        var = total(dx.square())
        a = torch.where(var>1e-10*count,(total(dx*(y-my[group]))/var).clamp_min(0.),1.)
        return torch.stack((a,my-a*mx,count),1).tolist()

    def fit(self, key, tiles, samples, ref, mode):
        self.cuda_lines = None
        if tiles[0].nodes.is_cuda:
            tile = tiles[0]
            if not hasattr(ref,'gpu_delays') or ref.gpu_delays.device!=tile.nodes.device:
                ref.gpu_delays,ref.gpu_slews,ref.gpu_arrivals = [
                    torch.as_tensor(v,device=tile.nodes.device) for v in (ref.delays,ref.slews,ref.arrivals)]
            delay,slew = samples[0]
            self.rows[key] = dict(delay=self.gpu_lines(delay,ref.gpu_delays[mode,tile.edges],tile.delay_group,4),
                                  slew=self.gpu_lines(slew,ref.gpu_slews[mode,tile.nodes],tile.nodes%2,2))
            return
        edges = np.concatenate([tile.edges.numpy() for tile in tiles])
        nodes = np.concatenate([tile.nodes.numpy() for tile in tiles])
        groups = np.concatenate([tile.delay_group.numpy() for tile in tiles])
        delays, slews = [np.concatenate([x[i].detach().numpy() for x in samples]) for i in (0,1)]
        data = {}
        for name,x,y,group,count in (
                ('delay',delays,ref.delays[mode,edges],groups,4),
                ('slew',slews,ref.slews[mode,nodes],nodes%2,2)):
            data[name] = [affine(x[group==j],y[group==j]) for j in range(count)]
        self.rows[key] = data

    def bind(self, key, tiles):
        row = self.rows[key]
        dp,sp = [torch.as_tensor(row[k],dtype=torch.float64,device=tiles[0].nodes.device) for k in ('delay','slew')]
        for tile in tiles:
            delay = dp[tile.delay_group,:2].T.contiguous()
            slew = sp[tile.nodes%2,:2].T.contiguous()
            if self.local:
                db,sb = self.local_biases(tile.nodes.device)
                mode = int(key.startswith('min/'))
                delay[1] += db[tile.edges,mode]
                slew[1] += sb[tile.nodes,mode]
            self.coefficients[key,id(tile)] = delay,slew

    def fit_arrival(self, key, nodes, arrivals, ref, mode):
        if self.local:
            self.rows[key]["arrival"] = [[1.,0.,0] for _ in range(6)]
            self.bind_arrival(key,nodes)
            return
        # Among the JPEG tags only the first two contain physical arrival times.
        pred = arrivals[:,:2].amax(dim=1) if arrivals.ndim==2 else arrivals
        if nodes.is_cuda:
            self.rows[key]['arrival'] = self.gpu_lines(pred,ref.gpu_arrivals[mode,nodes],self.device_groups(nodes.device)[nodes],6)
            self.bind_arrival(key,nodes)
            return
        x, y = pred.detach().numpy(), ref.arrivals[mode,nodes.numpy()]
        groups = self.arrival_group[nodes.numpy()]
        self.rows[key]['arrival'] = [affine(x[groups==j],y[groups==j]) for j in range(6)]
        self.bind_arrival(key,nodes)

    def bind_arrival(self, key, nodes):
        params = torch.as_tensor(self.rows[key]['arrival'],dtype=torch.float64,device=nodes.device)
        self.arrival_coefficients[key] = params[self.device_groups(nodes.device)[nodes],:2].T.contiguous()

    def correct_arrival(self, key, arrivals):
        a,b = self.arrival_coefficients[key]
        if arrivals.ndim==2:
            a,b = a[:,None],b[:,None]
        valid = arrivals.isfinite()
        return torch.where(valid,a*torch.where(valid,arrivals,0.)+b,arrivals)

    def validate(self, timer):
        self.cuda_lines = None
        expected = {f'{mode}/{level}' for mode in ('max','min') for level in timer.level_ids}
        if set(self.rows)!=expected or self.signature!=timer.g.signature:
            raise ValueError('Layer calibration graph signature or level mismatch')
        for row in self.rows.values():
            for k,n in [('delay',4),('slew',2),('arrival',6)]:
                vals = np.asarray(row[k],dtype=float)
                if vals.shape!=(n,3) or not np.isfinite(vals).all() or np.any(vals[:,[0,2]]<0):
                    raise ValueError('Invalid layer coefficients')
        for mode in ('max','min'):
            for level,(nodes,tiles) in zip(timer.level_ids,timer.layers):
                key = f'{mode}/{level}'
                self.bind(key,tiles)
                self.bind_arrival(key,nodes)

    def save(self, path):
        path = Path(path)
        payload = dict(version=2,rf_cap_crpr=not self.legacy_physics,signature=self.signature,layers=self.rows)
        if self.local:
            with NamedTemporaryFile('wb',dir=path.parent,delete=False) as f:
                db,sb = (v.cpu().numpy() for v in self.biases)
                np.savez(f,delay=db,slew=sb)
            tmp = Path(f.name)
            digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
            side = path.with_name(f'{path.stem}.{digest[:16]}.npz')
            os.replace(tmp,side)
            payload.update(version=3,local_file=side.name,sha256=digest)
        with NamedTemporaryFile('w',dir=path.parent,delete=False) as f:
            json.dump(payload,f,allow_nan=False)
        os.replace(f.name,path)

    @classmethod
    def load(cls, path, timer):
        path = Path(path)
        obj = json.loads(path.read_text())
        if obj['version'] not in (2,3) or obj['signature']!=timer.g.signature:
            raise ValueError('Incompatible layer calibration')
        cal = cls(timer.g,obj['layers'],obj['version']==3)
        cal.legacy_physics = obj['version']==2 and not obj.get('rf_cap_crpr',False)
        if cal.local:
            side = path.with_name(obj['local_file'])
            with side.open('rb') as f:
                if hashlib.sha256(f.read()).hexdigest()!=obj['sha256']:
                    raise ValueError('Local calibration checksum mismatch')
                f.seek(0)
                with np.load(f,allow_pickle=False) as data:
                    arrays = [data[k] for k in ('delay','slew')]
            for x,n in zip(arrays,cal.local_sizes):
                if x.dtype!=np.float32 or x.shape!=(n,2) or not np.isfinite(x).all():
                    raise ValueError('Invalid local electrical calibration')
            cal.biases = tuple(torch.as_tensor(x,device=timer.device) for x in arrays)
        cal.validate(timer)
        if timer.cuda_layers is not None:
            cal.cuda_weights(timer)
        return cal
