"""Check the native hard WNS/TNS pullback on active driver loads and RF arc offsets."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--designs',nargs='+',default=['aes','jpeg'])
    p.add_argument('--objectives',nargs='+',default=['wns','tns'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',nargs='+',type=float,default=[0.002,0.0002])
    a=p.parse_args()
    data={}
    with TemporaryDirectory() as tmp:
        archive=Path(tmp)/'grad.npz'
        for name in a.designs:
            data[name]={}
            for objective in a.objectives:
                cli=[sys.executable,'-m','dsta','design','benchmarks/'+name,'--objective',objective]
                def run(*args):
                    return json.loads(subprocess.check_output(cli+list(args),cwd=ROOT))
                base=run('--physical-gradients',str(archive))
                rows=[]
                with np.load(archive,allow_pickle=False) as arrays:
                    for h in ('setup','hold'):
                        field=objective+'_ps'
                        for var,axis,flag in [('dload','net_names','--load'),('ddelay','edge_ids','--native-edge-delay')]:
                            grads=arrays[h+'_'+var]
                            nz=np.flatnonzero(abs(grads)>1e-7)
                            if not len(nz): continue
                            # Evenly sample the ordered nonzeros; include both signs when available.
                            best=int(nz[np.argmax(abs(grads[nz]))])
                            ids=list(dict.fromkeys([best,int(nz[len(nz)//2])]))
                            for i in ids:
                                param=str(arrays[axis][i])
                                points={}
                                for eps in a.steps:
                                    plus=run(flag,param,str(eps))['timing'][h][field]
                                    minus=run(flag,param,str(-eps))['timing'][h][field]
                                    points[str(eps)]=dict(plus=plus,minus=minus,fd=(plus-minus)/(2*eps))
                                rows.append(dict(check=h,parameter=param,type=var,analytic=float(grads[i]),
                                                 nominal=base['timing'][h][field],samples=points))
                data[name][objective]=dict(rows=rows,backward_s=base['backward_seconds'])
                a.output.write_text(json.dumps(data,indent=2)+'\n')
                print(name,objective,flush=True)

if __name__=='__main__':
    main()
