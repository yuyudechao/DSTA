"""Time complete OpenROAD/OpenSTA processes without endpoint export."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter
from examples.profile_designs import DESIGNS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--openroad',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--repeats',type=int,default=3)
    args=p.parse_args()
    rows={}
    for name in DESIGNS:
        rows[name]=[]
        for _ in range(args.repeats):
            start=perf_counter()
            log=subprocess.check_output([args.openroad,'-no_init','-exit','examples/native_design.tcl'],
                                        env=dict(os.environ,DSTA_DESIGN=name,DSTA_SCENE='TC'),text=True)
            elapsed=perf_counter()-start
            stamp=next(line.split()[1:] for line in log.splitlines() if line.startswith('DSTA_NATIVE '))
            rows[name].append(dict(wall_s=elapsed,analysis_s=float(stamp[0]),slack_ps=list(map(float,stamp[1:]))))
            args.output.write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':
    main()
