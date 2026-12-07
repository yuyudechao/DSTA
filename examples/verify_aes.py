"""Run from the project root with python -m examples.verify_aes."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from dsta.design_cli import errors, load_calibration, metrics, reference, save_calibration
from dsta.design_graph import DesignGraph
from dsta.design_timing import DesignTimer


def verify(scene, root, workers):
    design = Path('benchmarks/aes')
    graph = DesignGraph(design,scene,workers)
    timer = DesignTimer(graph,workers)
    # Independent analysis and both derivative arrays are computed before reading any reference.
    raw, gradients, run = timer.evaluate(objective='tns')
    if workers > 1:
        assert graph.stats['graph_workers_used'] > 1 and run['propagation_threads_used'] > 1
    serial_graph = DesignGraph(design,scene,1)
    serial = DesignTimer(serial_graph,1)
    for attr in ('src','dst','dt','st','net','wire','wire_r','cap','level'):
        np.testing.assert_array_equal(getattr(graph,attr),getattr(serial_graph,attr))
    assert serial.keys == timer.keys
    serial_values, serial_grads, serial_run = serial.evaluate(objective='tns')
    for k,v in raw.items():
        np.testing.assert_array_equal(v,serial_values[k])
    for k,v in gradients.items():
        np.testing.assert_allclose(v,serial_grads[k],rtol=1e-12,atol=1e-10)
    res = dict(graph=graph.stats,parallel=run,serial={**serial_graph.stats,**serial_run},
               max_serial_parallel_slack_error_ps=max(float(max(abs(v-serial_values[k]))) for k,v in raw.items()),
               max_serial_parallel_gradient_error=max(float(max(abs(v-serial_grads[k]))) for k,v in gradients.items()))
    nominal = reference(root/'reference'/f'{scene}.baseline.tsv',timer,baseline=True)
    offsets = {k:nominal[k]-v for k,v in raw.items()}
    cal = root/f'{scene}.calibration.json'
    save_calibration(cal,timer,offsets)
    loaded = load_calibration(cal,timer)
    corrected, _, _ = timer.evaluate(offsets=loaded)
    res['baseline'] = {k:dict(independent=metrics(v),reference=metrics(nominal[k]),
                         raw_error=errors(v,nominal[k]),calibrated_error=errors(corrected[k],nominal[k]))
                       for k,v in raw.items()}
    for k in raw:
        np.testing.assert_allclose(corrected[k],nominal[k],rtol=0,atol=1e-10)
    res['held_out'] = {}
    for trial,change in [('output_plus_2ff',dict(output_load=2.)),('input_slew_12ps',dict(input_slew=12.))]:
        pred,_,_ = timer.evaluate(offsets=loaded,**change)
        target = reference(root/'reference'/f'{scene}.{trial}.tsv',timer)
        res['held_out'][trial] = {}
        for k,v in pred.items():
            active = abs(target[k]-nominal[k]) > .001
            assert active.any(), (scene,trial,k)
            res['held_out'][trial][k] = dict(reference=metrics(target[k]),calibrated=metrics(v),
                 all_error=errors(v,target[k]),changed_error=errors(v[active],target[k][active]),
                 uncorrected_error=errors(v-loaded[k],target[k]), unchanged_prediction_error=errors(nominal[k][active],target[k][active]))
    res['central_differences'] = {}
    for kind in ('dload','ddelay'):
        v = gradients['setup_'+kind]
        i = int(abs(v).argmax())
        step = 1.e-5
        name = graph.net_names[i] if kind=='dload' else i
        arg = 'loads' if kind=='dload' else 'edge_delays'
        samples = [metrics(timer.evaluate(**{arg:{name:sign*step}})[0]['setup'])['tns_ps'] for sign in (-1,1)]
        fd = (samples[1]-samples[0])/(2*step)
        np.testing.assert_allclose(fd,v[i],rtol=1e-4,atol=2e-4)
        res['central_differences'][kind] = dict(parameter=name,analytic=float(v[i]),finite_difference=fd)
    return res


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--results',type=Path,default=Path('results/aes'))
    args=p.parse_args()
    for corner in ('TC','BC','WC'):
        start=perf_counter()
        data=verify(corner,args.results,args.workers)
        (args.results/f'{corner}.validation.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
        print(f'{corner} passed in {perf_counter()-start:.1f} s',flush=True)
