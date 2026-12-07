"""Compare resident forward sweeps at a fixed work point and against OpenSTA endpoints."""
import argparse
import json
import os
from pathlib import Path
from statistics import median

import numpy as np
import torch

from dsta.design_graph import DesignGraph
from dsta.design_timing import DesignTimer
from dsta.design_cli import errors, metrics, reference
from dsta.layer_calibration import LayerCalibration


def compare(design,args):
    result = Path('results')/design
    g = DesignGraph(Path('benchmarks')/design,args.scene,args.workers,args.device,Path('cache/graphs'))
    timer = DesignTimer(g,args.workers,args.device,inference_only=True)
    model = LayerCalibration.load(result/f'{args.scene}.layers.json',timer)
    native = reference(result/'reference'/f'{args.scene}.native.tsv',timer)
    widths = (1,2,4,8)
    samples = {k:[] for k in widths}
    endpoints = {}
    for step in range(args.repeats+4):
        for k in widths if step%2==0 else widths[::-1]:
            slack,_,stats = timer.evaluate(model=model,candidates=k)
            if stats['kernel']!='cuda_fused':
                raise RuntimeError('Build dsta.design_cuda for this GPU benchmark')
            if step>=4:
                samples[k].append(stats['propagate_and_gradient_seconds']*1000)
            endpoints[k]=slack
    report = {}
    for k in widths:
        checks = {}
        for check,ref in native.items():
            active = np.flatnonzero(np.isfinite(ref))
            v = endpoints[k][check]
            np.testing.assert_array_equal(np.isfinite(ref),np.isfinite(v))
            def worst(values):
                return int(active[np.argmax(abs(values[active]-ref[active]))])
            def describe(i):
                name,rf = timer.keys[i]
                return dict(pin=name,edge=('rise','fall')[rf],dsta_ps=float(v[i]),opensta_ps=float(ref[i]))
            checks[check] = dict(error=errors(v,ref),worst=describe(worst(v)),
                                 single_worst_endpoint=describe(worst(endpoints[1][check])),timing=metrics(v))
        report[k]=dict(median_ms=median(samples[k]),runs_ms=samples[k],checks=checks)
    for i in range(args.gradient_repeats+1):
        for k in (1,4) if i%2==0 else (4,1):
            slack,_,stats=timer.evaluate(model=model,candidates=k,objective='tns')
            if i:
                report[k].setdefault('tns_gradient_runs_ms',[]).append(stats['propagate_and_gradient_seconds']*1000)
            for check,v in slack.items():
                np.testing.assert_allclose(v,endpoints[k][check],rtol=0.,atol=1e-9)
    for k in (1,4):
        report[k]['tns_gradient_median_ms']=median(report[k]['tns_gradient_runs_ms'])
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',default='TC')
    p.add_argument('--device',default='cuda')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--repeats',type=int,default=32)
    p.add_argument('--gradient-repeats',type=int,default=5)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    cpus=sorted(os.sched_getaffinity(0))
    if not 1<=a.workers<=len(cpus) or min(a.repeats,a.gradient_repeats)<1:
        p.error('Invalid worker or repeat count')
    os.sched_setaffinity(0,cpus[:a.workers])
    report=dict(scene=a.scene,affinity=cpus[:a.workers],gpu=torch.cuda.get_device_name(a.device),
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),warmups=4,repeats=a.repeats,gradient_repeats=a.gradient_repeats,gradient_warmups=1,
                designs={d:compare(d,a) for d in ('aes','jpeg')})
    path=a.output or Path(f'results/runtime/{a.scene}.candidates.json')
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
