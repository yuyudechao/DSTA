"""Independent post-CTS timer with optional layer-wise affine calibration."""
import argparse
import csv
import json
import os
from time import perf_counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .design_graph import DesignGraph
from .design_timing import DesignTimer
from .layer_calibration import LayerCalibration, Observations


def metrics(values):
    by_pin = values.reshape(-1,2).min(axis=1).clip(max=0.)
    return dict(wns_ps=float(by_pin.min()), tns_ps=float(by_pin.sum()))


def reference(path, timer, *, baseline=False):
    graph = timer.g
    with path.open() as stream:
        meta = stream.readline().rstrip().split('\t')
        if len(meta)!=5 or meta[:2]!=['#dsta-reference-v1',graph.scene] or tuple(meta[3:])!=graph.reference_ids:
            raise ValueError(f'Reference design/scene/SDC mismatch in {path}')
        if baseline and meta[2]!='baseline':
            raise ValueError('Calibration needs a nominal reference')
        rows = {'setup':{}, 'hold':{}}
        for row in csv.DictReader(stream,delimiter='\t'):
            key = row['endpoint'], int(row['rf'])
            check = rows[row['check']]
            value = float(row['slack_ps'])
            if not np.isfinite(value):
                raise ValueError(f'Nonfinite reference slack for {key}')
            check[key] = min(value, check.get(key,np.inf))
    result = {}
    for check, data in rows.items():
        missing = (set(data)-set(timer.keys) if graph.sdc.max_delays else set(timer.keys).symmetric_difference(data))
        if missing:
            raise ValueError(f'{len(missing)} unmatched {check} RF endpoints, e.g. {sorted(missing)[:3]}')
        result[check] = np.array([data.get(k,np.inf) for k in timer.keys])
    return result


class EndpointOffsets(dict):
    legacy_physics = False


def save_calibration(path, timer, offsets, candidates=4):
    payload = dict(version=1, candidates=getattr(offsets,'candidates',candidates), rf_cap_crpr=not getattr(offsets,"legacy_physics",False), signature=timer.g.signature, keys=timer.keys,
                   offsets={k:v.tolist() for k,v in offsets.items()})
    with NamedTemporaryFile('w',dir=path.parent,delete=False) as stream:
        json.dump(payload,stream,allow_nan=False)
    os.replace(stream.name,path)


def load_calibration(path, timer):
    obj = json.loads(path.read_text())
    if obj['version']!=1 or obj['signature']!=timer.g.signature or list(map(tuple,obj['keys']))!=timer.keys:
        raise ValueError('Calibration was created for different timing inputs or endpoint IDs')
    values = EndpointOffsets((k,np.asarray(obj['offsets'][k],dtype=float)) for k in ('setup','hold'))
    values.legacy_physics = not obj.get('rf_cap_crpr',False)
    values.candidates = obj.get('candidates',1)
    if values.candidates not in (1,2,4,8):
        raise ValueError('Invalid offset calibration candidate count')
    if any(v.shape!=(len(timer.keys),) or not np.isfinite(v).all() for v in values.values()):
        raise ValueError('Invalid calibration vector')
    return values


def errors(predicted, expected):
    common = np.isfinite(predicted) & np.isfinite(expected)
    diff = abs(predicted[common]-expected[common])
    if not diff.size:
        raise ValueError('No common finite reference endpoints')
    return dict(rf_samples=len(diff), reference_only=int((~np.isfinite(predicted) & np.isfinite(expected)).sum()),
                dsta_only=int((np.isfinite(predicted) & ~np.isfinite(expected)).sum()), mae_ps=float(np.mean(diff)),
                p95_ps=float(np.quantile(diff,.95)), max_ps=float(np.max(diff)))


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m dsta design',description=__doc__, epilog=(
        'Native CUDA options include --physical-gradients FILE, --profile, --trace-pins FILE '
        'and --candidates all. The native engine accepts any positive candidate count.'))
    p.add_argument('design',type=Path,help='design directory or standalone design.json manifest')
    p.add_argument('--scene',default='TC')
    p.add_argument('--backend',choices=('auto','torch','native'),default='auto')
    p.add_argument('--device',default='auto',help='auto, cpu, cuda, or cuda:N')
    cache = p.add_mutually_exclusive_group()
    cache.add_argument('--cache-dir',type=Path,default=Path(__file__).resolve().parents[1]/'cache/graphs')
    cache.add_argument('--no-cache',action='store_true',help='read inputs and rebuild the graph without caching')
    p.add_argument('--workers',type=int,default=min(4,os.cpu_count() or 1))
    p.add_argument('--candidates',type=int,choices=(1,2,4,8),default=4,help='distinct launch clocks retained per RF pin before CRPR')
    p.add_argument('--load',action='append',nargs=2,default=[],metavar=('NET','DELTA_FF'))
    p.add_argument('--edge-delay',action='append',nargs=2,default=[],metavar=('RF_ARC','DELTA_PS'))
    p.add_argument('--output-load',type=float,default=0.,help='external load on each output port (fF)')
    p.add_argument('--input-slew',type=float,default=0.,help='transition on data input ports (ps)')
    p.add_argument('--gradients',type=Path,metavar='FILE.npz')
    p.add_argument('--objective',choices=('wns','tns'),default='wns')
    cal = p.add_mutually_exclusive_group()
    cal.add_argument('--fit-layers',type=Path,metavar='LOCAL.tsv.gz',
                     help='fit layer-wise delay and slew responses with local nominal electrical observations')
    cal.add_argument('--fit-reference',type=Path,metavar='BASELINE.tsv',
                     help='reproduce the legacy v1 per-endpoint offset calibration')
    cal.add_argument('--calibration',type=Path,metavar='CAL.json',
                     help='apply saved coefficients during independent timing analysis')
    p.add_argument('--save-calibration',type=Path,metavar='CAL.json')
    p.add_argument('--compare',type=Path,metavar='REFERENCE.tsv')
    p.add_argument('--endpoints',type=Path,metavar='OUTPUT.tsv')
    a = p.parse_args(argv)
    if a.backend=="native": p.error("native CUDA backend unavailable or incompatible options")
    if bool(a.fit_reference or a.fit_layers)!=bool(a.save_calibration):
        p.error('use --fit-layers or --fit-reference together with --save-calibration')
    if (a.fit_reference or a.fit_layers) and (a.load or a.edge_delay or a.output_load or a.input_slew):
        p.error('fit the calibration at the nominal design')
    try:
        import torch
        device = ('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
        device = torch.device(device)
        if device.type not in ('cpu','cuda') or (device.type=='cuda' and not torch.cuda.is_available()):
            raise ValueError(f'Unavailable device {device}')
        graph = DesignGraph(a.design,a.scene,a.workers,device,None if a.no_cache else a.cache_dir)
        t0 = perf_counter()
        timer = DesignTimer(graph,a.workers,device,inference_only=not (a.gradients or a.fit_layers))
        loads, shifts = {}, {}
        for name,value in a.load:
            loads[name] = loads.get(name,0.) + float(value)
        for idx,value in a.edge_delay:
            idx = int(idx)
            shifts[idx] = shifts.get(idx,0.) + float(value)
        offsets = model = fit = None
        if a.fit_layers:
            fit = Observations(a.fit_layers,graph)
            model = LayerCalibration(graph,local=True)
        if a.calibration:
            if json.loads(a.calibration.read_text()).get('version') in (2,3):
                model = LayerCalibration.load(a.calibration,timer)
            else:
                offsets = load_calibration(a.calibration,timer)
        if a.fit_reference and graph.sdc.max_delays:
            raise ValueError('Use --fit-layers for designs with path-delay budgets')
        if device.type=='cuda':
            torch.cuda.synchronize(device)
        setup_seconds = perf_counter()-t0
        values, grads, stats = timer.evaluate(loads=loads,edge_delays=shifts,output_load=a.output_load,
            input_slew=a.input_slew, candidates=a.candidates, offsets=offsets, model=model, fit=fit, objective=a.objective if a.gradients else None)
        summary = dict(scene=a.scene,timer_setup_seconds=setup_seconds,clock_period_ps=graph.sdc.period,**graph.stats,**stats,
                       state='layer_calibrated' if model is not None else ('calibrated' if a.calibration else 'independent'),
                       endpoint_pins=int(np.logical_or.reduce([np.isfinite(v.reshape(-1,2)).any(axis=1) for v in values.values()]).sum()), timing={k:metrics(v) for k,v in values.items()})
        if a.fit_layers:
            model.save(a.save_calibration)
        if a.fit_reference:
            ref = reference(a.fit_reference,timer,baseline=True)
            offsets = {k:ref[k]-v for k,v in values.items()}
            save_calibration(a.save_calibration,timer,offsets,a.candidates)
            summary['fit_error_before_correction'] = {k:errors(v,ref[k]) for k,v in values.items()}
        if a.compare:
            ref = reference(a.compare,timer)
            summary['comparison'] = {k:errors(v,ref[k]) for k,v in values.items()}
        if a.endpoints:
            with a.endpoints.open('w') as stream:
                writer = csv.writer(stream,delimiter='\t',lineterminator='\n')
                writer.writerow(['check','endpoint','rf','slack_ps'])
                for k,v in values.items():
                    writer.writerows((k,*key,value) for key,value in zip(timer.keys,v) if np.isfinite(value))
        if a.gradients:
            summary['gradient_model']='torch_calibrated' if model or offsets else 'torch_graph'
            with a.gradients.open('wb') as stream:
                np.savez_compressed(stream,model=summary['gradient_model'],objective=a.objective,net_names=graph.net_names,pin_names=graph.names,
                    edge_src_rf=graph.src,edge_dst_rf=graph.dst,edge_delay_table=graph.dt,**grads)
        print(json.dumps(summary,indent=2,allow_nan=False))
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        p.exit(1,f'dsta: {exc}\n')
