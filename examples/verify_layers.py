"""Compare saved TC layer models with native endpoints and check their timing derivatives."""
import argparse
import json
from pathlib import Path

import numpy as np

from dsta.design_cli import metrics, errors, reference
from dsta.design_graph import DesignGraph
from dsta.design_timing import DesignTimer
from dsta.layer_calibration import LayerCalibration


def verify(design, workers, scene, device="cpu"):
    directory = Path('results')/design
    timer = DesignTimer(DesignGraph(Path('benchmarks')/design,scene,workers,device),workers,device)
    model = LayerCalibration.load(directory/f'{scene}.layers.json',timer)
    expected = reference(directory/'reference'/f'{scene}.native.tsv',timer)
    raw,_,_ = timer.evaluate()
    predicted,grads,_ = timer.evaluate(model=model,objective='tns')
    plain,_,_ = timer.evaluate(model=model)
    no_crpr,_,_ = timer.evaluate(model=model,crpr=False)
    report = {}
    for check,values in predicted.items():
        np.testing.assert_allclose(values,plain[check],rtol=0,atol=1e-9)
        np.testing.assert_array_equal(np.isfinite(values),np.isfinite(expected[check]))
        report[check] = dict(independent=metrics(raw[check]),calibrated=metrics(values),
                             reference=metrics(expected[check]),before=errors(raw[check],expected[check]),
                             after=errors(values,expected[check]),
                             without_crpr=dict(timing=metrics(no_crpr[check]),error=errors(no_crpr[check],expected[check])))
    for check in ('setup','hold'):
        report[check+'_tns_derivative'] = {}
        for param,options in [('dload','loads'),('ddelay','edge_delays')]:
            vector = grads[check+'_'+param]
            assert np.isfinite(vector).all()
            index = int(np.argmax(abs(vector)))
            key = timer.g.net_names[index] if param=='dload' else index
            eps = 1e-5
            samples = [metrics(timer.evaluate(model=model,**{options:{key:eps*sign}})[0][check])['tns_ps']
                       for sign in (-1,1)]
            fd = (samples[1]-samples[0])/(2*eps)
            np.testing.assert_allclose(fd,vector[index],rtol=5e-4,atol=.005)
            report[check+'_tns_derivative'][param] = dict(input=key,autograd=vector[index],finite_difference=fd)
    if (directory/'reference'/f'{scene}.input_slew_12ps.tsv').is_file():
        report['held_out'] = {}
        report['held_out_changed'] = {}
        trials = [('input_slew_12ps',dict(input_slew=12.)),('output_plus_2ff',dict(output_load=2.))]
        clock_trial = 'clock_branch_plus_5ps'
        if (directory/'reference'/f'{scene}.{clock_trial}.tsv').is_file():
            g = timer.g
            a,y = (g.names.index('clkbuf_2_3_0_clk/'+pin) for pin in ('A','Y'))
            arcs = np.flatnonzero((g.src//2==a)&(g.dst//2==y))
            assert arcs.size==2
            trials.append((clock_trial,dict(edge_delays={i:5. for i in arcs})))
        for trial,params in trials:
            target = reference(directory/'reference'/f'{scene}.{trial}.tsv',timer)
            predicted,_,_ = timer.evaluate(model=model,**params)
            report['held_out'][trial] = {}
            report['held_out_changed'][trial] = {}
            for k,v in predicted.items():
                np.testing.assert_array_equal(np.isfinite(v),np.isfinite(target[k]))
                report['held_out'][trial][k] = errors(v,target[k])
                finite = np.isfinite(target[k]) & np.isfinite(expected[k])
                changed = np.flatnonzero(finite)[abs(target[k][finite]-expected[k][finite])>0.001]
                if trial==clock_trial:
                    assert changed.size, 'The native clock annotation did not change any slack'
                report['held_out_changed'][trial][k] = (errors(v[changed],target[k][changed])
                                                        if changed.size else {'rf_samples':0})
    suffix = '.cuda' if device.startswith('cuda') else ''
    (directory/f'{scene}.layer-validation{suffix}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('design',choices=('jpeg','aes'))
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--scene',default='TC')
    args = parser.parse_args()
    verify(args.design,args.workers,args.scene,args.device)
