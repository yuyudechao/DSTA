"""Compare CPU and CUDA subgradients in the same electrical state and objective."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from dsta.native_design import NativeSession
from examples.profile_designs import DESIGNS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--designs',nargs='+',default=DESIGNS)
    p.add_argument('--candidates',type=int,default=8)
    args=p.parse_args()
    data={}
    for name in args.designs:
        session=NativeSession('benchmarks/'+name)
        row=data[name]={}
        for obj in ('wns','tns'):
            gradients=[]
            runs=row[obj]={}
            for backend in ('cpu','gpu'):
                times=[]
                for i in range(2):
                    start=perf_counter()
                    result=session.evaluate(objective=obj,reverse=backend,candidates=args.candidates)
                    times.append([perf_counter()-start,result['backward_seconds']])
                runs[backend]=times
                gradients.append(result['gradients'])
            for h in ('setup','hold'):
                for axis,key in [('dload','net_names'),('ddelay','edge_ids')]:
                    a,b=[dict(zip(g[key],g[h+'_'+axis])) for g in gradients]
                    diff=max((abs(a.get(i,0.)-b.get(i,0.)) for i in a.keys()|b.keys()),default=0.)
                    runs[h+'_'+axis+'_linf']=diff
            args.output.write_text(json.dumps(data,indent=2)+'\n')
            print(name,obj,flush=True)
        del session


if __name__=='__main__':
    main()
