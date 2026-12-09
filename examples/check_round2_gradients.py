"""Stratified finite differences of a joint setup/hold WNS/TNS objective."""
import argparse
import json
import random
import re
from pathlib import Path

from dsta.native_design import NativeSession
from examples.profile_designs import DESIGNS

WEIGHTS={'setup': {'wns':1.,'tns':1/32}, 'hold':{'wns':.5,'tns':1/64}}


def value(timing):
    return sum(w*timing[h][obj+'_ps'] for h,terms in WEIGHTS.items() for obj,w in terms.items())


def audit(name,scene,seed):
    design=Path('benchmarks')/name
    timer=NativeSession(design,scene=scene)
    rng=random.Random(seed)
    row={}
    for changed in (False,True):
        base={} if not changed else {edit_net:0.013}
        nom=timer.evaluate(loads=base,objective='wns')
        gradients={o:(nom if o=='wns' else timer.evaluate(loads=base,objective=o))['gradients'] for o in ('wns','tns')}
        if not changed:
            g=gradients['wns']
            if not g['net_names']: break
            edit_net=g['net_names'][max(range(len(g['net_names'])),key=lambda i:abs(g['setup_dload'][i])+abs(g['hold_dload'][i]))]
        origin=value(nom['timing'])
        samples=[]
        for axis,key,kw in [('dload','net_names','loads'),('ddelay','edge_ids','edge_delays')]:
            all_terms={}
            for obj,g in gradients.items():
                for h in WEIGHTS:
                    for i,x in zip(g[key],g[h+'_'+axis]):
                        if x: all_terms.setdefault(i,{})[h,obj]=x
            active=list(all_terms)
            weighted=lambda p:sum(WEIGHTS[h][o]*x for (h,o),x in all_terms.get(p,{}).items())
            nz=sorted((p for p in active if abs(weighted(p))>1e-8),key=lambda p:abs(weighted(p)))
            if not nz:continue
            if kw=='edge_delays': zero=next(x for x in (rng.randrange(nom['rf_arcs']) for _ in range(1000)) if x not in all_terms)
            else:
                text=(design/'input.def').read_text().split('\nNETS ',1)[1].split('END NETS',1)[0]
                nets=re.findall(r'^\s*-\s+(\S+)',text,re.M)
                zero=next(x for x in (rng.choice(nets) for _ in range(1000)) if x not in all_terms)
                del text,nets
            directions=[('random-zero',{zero:1.}),('small-nonzero',{rng.choice(nz[:max(1,len(nz)//4)]):1.}),
                        ('large-nonzero',{rng.choice(nz[-max(1,len(nz)//4):]):1.})]
            near=[p for p in nz if all(o!='wns' for h,o in all_terms[p])]
            if near: directions.append(('tns-only',{rng.choice(near):1.}))
            if axis=='ddelay':
                g=gradients['tns']
                nz_set=set(nz)
                for clock in [True,False]:
                    group=[p for p,s in zip(g[key],g['src_pin']) if ('clk' in s.lower())==clock and p in nz_set]
                    if group: directions.append(('clock-name' if clock else 'data-name',{rng.choice(group):1.}))
            vec={p:rng.uniform(-1.,1.) for p in rng.sample(nz,min(8,len(nz)))}
            length=sum(x*x for x in vec.values())**.5
            directions.append(('unit-direction',{p:x/length for p,x in vec.items()}))
            for label,vec in directions:
                prediction=sum(weighted(p)*w for p,w in vec.items())
                record=dict(axis=axis,stratum=label,parameters=list(vec.items()),analytic=prediction,steps=[])
                for eps in (.002,.0002):
                    def evaluate(sign):
                        loads=dict(base)
                        edits=loads if kw=='loads' else {}
                        for p,w in vec.items(): edits[p]=edits.get(p,0.)+sign*eps*w
                        try:
                            return value(timer.evaluate(loads=loads,edge_delays=edits if kw=='edge_delays' else {})['timing'])
                        except RuntimeError as exc:
                            if 'Negative near-end capacitance' in str(exc): return None
                            raise
                    plus,minus=evaluate(1),evaluate(-1)
                    right=None if plus is None else (plus-origin)/eps
                    left=None if minus is None else (origin-minus)/eps
                    if left is None and right is None: continue
                    fd=right if left is None else left if right is None else (left+right)/2
                    record['steps'].append(dict(eps=eps,right=right,left=left,fd=fd,absolute=abs(fd-prediction)))
                samples.append(record)
        row['edited' if changed else 'nominal']=dict(base=base,objective=origin,samples=samples)
    undo=timer.evaluate(objective='wns')
    row['undo_wns']=undo['timing']
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--designs',nargs='+',default=DESIGNS)
    p.add_argument('--scene',default='TC')
    p.add_argument('--seed',type=int,default=2702)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    rows={}
    for name in args.designs:
        rows[name]=audit(name,args.scene,args.seed)
        args.output.write_text(json.dumps(rows,indent=2)+'\n')
        print(name,flush=True)


if __name__=='__main__':
    main()
