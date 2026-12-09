"""Resolve the step dependence of the largest load-coordinate FD discrepancies."""
import argparse
import json
from pathlib import Path

from dsta.native_design import NativeSession


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--designs',nargs='+',default=['jpeg','nyuzi'])
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    data={}
    for design,objective,net in [('jpeg','tns','_012187_'),('nyuzi','wns','_102088_')]:
        if design not in args.designs:continue
        timer=NativeSession('benchmarks/'+design)
        row=data[design]={}
        for offset in [0.,.0001,-.0001]:
            status=timer.evaluate(loads={net:offset},objective=objective)
            g=status['gradients']
            grad=dict(zip(g['net_names'],g['setup_dload'])).get(net,0.)
            y=status['timing']['setup'][objective+'_ps']
            samples=[]
            for eps in [2e-3,2e-4,2e-5,2e-6,2e-7,2e-8]:
                at=lambda x:timer.evaluate(loads={net:x})['timing']['setup'][objective+'_ps']
                samples.append(dict(eps=eps,right=(at(offset+eps)-y)/eps,left=(y-at(offset-eps))/eps))
            row[offset]=dict(net=net,objective=objective,nominal=y,analytic=grad,samples=samples)
        args.output.write_text(json.dumps(data,indent=2)+'\n')
        del timer


if __name__=='__main__':
    main()
