"""Compare every RF arrival, slew, retained tag, candidate and endpoint branch with fresh STA."""
import argparse
import json
import random
from pathlib import Path
from time import perf_counter

from dsta.native_design import NativeSession
from examples.profile_designs import DESIGNS


def run(name):
    path=Path('benchmarks')/name
    session=NativeSession(path,record_predecessors=True)
    base=session.evaluate(objective='tns')
    rng=random.Random(1702)
    g=base['gradients']
    nonclock=[i for i,s in enumerate(g['src_pin']) if 'clk' not in s.lower() and '/' in s]
    clock=[i for i,s in enumerate(g['src_pin']) if 'clk' in s.lower()]
    index=rng.choice(nonclock)
    local=g['edge_ids'][index]
    nets=rng.sample(g['net_names'],min(4,len(g['net_names'])))
    global_edits={x:.02 for x in rng.sample(range(base['rf_arcs']),min(8192,base['rf_arcs']//4))}
    edits=[('data',{local:.25},{}),('loads',{},dict.fromkeys(nets,.012)),
           ('joint',{local:-.19},dict.fromkeys(nets,.042)),('repeat',{local:-.19},dict.fromkeys(nets,.042)),
           ('clock',{g['edge_ids'][rng.choice(clock)]:.61} if clock else {},{}),
           ('distributed',global_edits,{}),('undo',{}, {})]
    rows={}
    stored={}
    for label,delay,load in edits:
        # Measure the actual change once without diagnostic transfers.
        start=perf_counter()
        result=session.evaluate(edge_delays=delay,loads=load)
        elapsed=perf_counter()-start
        check=session.evaluate(edge_delays=delay,loads=load,objective='wns',diagnostics=True)
        # The diagnostics describe the resident state produced by that timed update.
        stored[label]=(check['phase_states'],check['endpoint_states'],check['gradients'])
        rows[label]=dict(sparse=result['sparse_update'],scheduled_rf_pins=result['scheduled_rf_pins'],
                         changed_delays=len(delay),changed_loads=len(load),wall_s=elapsed,timing=result['timing'])
    del session
    for label,delay,load in edits:
        fresh=NativeSession(path,record_predecessors=True)
        start=perf_counter()
        ref=fresh.evaluate(edge_delays=delay,loads=load,objective='wns',diagnostics=True)
        reference_s=perf_counter()-start
        states,endpoints,grad=stored.pop(label)
        if states!=ref['phase_states'] or endpoints!=ref['endpoint_states'] or rows[label]['timing']!=ref['timing']:
            raise AssertionError((name,label,states,ref['phase_states'],endpoints,ref['endpoint_states']))
        differences={}
        for h in ('setup','hold'):
            for axis,key in [('dload','net_names'),('ddelay','edge_ids')]:
                a,b=[dict(zip(g[key],g[h+'_'+axis])) for g in (grad,ref['gradients'])]
                diff=max((abs(a.get(i,0.)-b.get(i,0.)) for i in a.keys()|b.keys()),default=0.)
                differences[h+'_'+axis]=diff
                if diff>1e-6: raise AssertionError((name,label,h,axis,diff))
        rows[label].update(phase_states=states,endpoint_states=endpoints,gradient_linf=differences,
                           fresh_diagnostic_and_backward_s=reference_s)
        del fresh
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--designs',nargs='+',default=DESIGNS)
    args=p.parse_args()
    data={}
    for name in args.designs:
        data[name]=run(name)
        args.output.write_text(json.dumps(data,indent=2)+'\n')
        print(name,flush=True)


if __name__=='__main__':
    main()
