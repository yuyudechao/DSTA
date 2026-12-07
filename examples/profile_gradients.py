"""Time the two first-order pullbacks and retain samples for electrical FD checks."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from dsta.design_graph import DesignGraph
from dsta.design_timing import DesignTimer
from dsta.design_cli import metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--arrays',type=Path)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--designs',nargs='+',default=['aes','aes/scan','jpeg','jpeg/scan','nyuzi','coralnpu'])
    a=p.parse_args()
    rows={}
    for name in a.designs:
        try:
            g=DesignGraph(Path('benchmarks')/name,'TC',4,'cuda',Path('cache/graphs'))
            timer=DesignTimer(g,4,'cuda')
            times=[]
            for _ in range(a.repeats+1):
                spans=[]
                original=torch.autograd.grad
                def timed(*args,**kwargs):
                    torch.cuda.synchronize()
                    start=perf_counter()
                    ret=original(*args,**kwargs)
                    torch.cuda.synchronize()
                    spans.append(perf_counter()-start)
                    return ret
                with patch.object(torch.autograd,'grad',timed):
                    values,grads,stats=timer.evaluate(objective='wns')
                times.append([stats['propagate_and_gradient_seconds'],sum(spans)])
            rows[name]=dict(warmup_s=times[0],evaluate_backward_s=times[1:],
                            timing={h:metrics(v) for h,v in values.items()})
            if a.arrays:
                a.arrays.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(a.arrays/(name.replace('/','-')+'.npz'),net_names=g.net_names,
                                    **grads,**values)
        except (RuntimeError,ValueError) as exc:
            rows[name]=dict(error=str(exc))
        print(name,rows[name],flush=True)
        a.output.write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':
    main()
