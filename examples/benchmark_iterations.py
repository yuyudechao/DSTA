"""Time changing parameter sets, then compare their gradients against complete GPU sweeps."""
import argparse
import json
import random
from pathlib import Path
from time import perf_counter

from dsta.native_design import NativeSession
from examples.profile_designs import DESIGNS


def snapshot(g):
    return {h+'_'+axis:dict(zip(g[key],g[h+'_'+axis])) for h in ('setup','hold')
            for axis,key in [('dload','net_names'),('ddelay','edge_ids')]}


def compare(name):
    data={}
    rng=random.Random(27)
    for mode in ('adaptive','full'):
        timer=NativeSession('benchmarks/'+name)
        base=timer.evaluate(objective='tns')
        if mode=='adaptive':
            grad=base['gradients']
            # Nonzero sensitivities make both the edit and its verification observable.
            nets=rng.sample(grad['net_names'],min(8,len(grad['net_names'])))
            arcs=rng.sample(grad['edge_ids'],min(16,len(grad['edge_ids'])))
            distributed=rng.sample(range(base['rf_arcs']),min(8192,base['rf_arcs']))
            reference={}
        for kind,ls,ds in [('one-load',nets[:1],[]),('one-delay',[],arcs[:1]),
                           ('joint',nets,arcs),('distributed',nets,distributed)]:
            row=data.setdefault(kind,{})
            times=[]
            for j in range(3):
                scale=(j+1)*.002
                loads={n:scale for n in ls}
                delays={d:scale if k%2 else -scale for k,d in enumerate(ds)}
                t=perf_counter()
                out=timer.evaluate(loads=loads,edge_delays=delays,objective='tns',full=mode=='full')
                elapsed=perf_counter()-t
                times.append(dict(wall_s=elapsed,backward_s=out['backward_seconds'],sparse=out['sparse_update'],
                                  rf_pins=out['scheduled_rf_pins']))
                if j==2:
                    ss=snapshot(out['gradients'])
                    if mode=='adaptive': reference[kind]=(out['timing'],ss)
                    else:
                        timing,prior=reference[kind]
                        if timing!=out['timing']: raise AssertionError((name,kind,timing,out['timing']))
                        errors={}
                        for key,a in prior.items():
                            b=ss[key]
                            errors[key]=max((abs(a.get(i,0.)-b.get(i,0.)) for i in a.keys()|b.keys()),default=0.)
                        if max(errors.values(),default=0.)>1e-5:raise AssertionError((name,kind,errors))
                        row['gradient_linf']=errors
            row[mode]=times
        del timer
    return data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--designs',nargs='+',default=DESIGNS)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    rows={}
    for d in args.designs:
        rows[d]=compare(d)
        args.output.write_text(json.dumps(rows,indent=2)+'\n')
        print(d,flush=True)


if __name__=='__main__':
    main()
