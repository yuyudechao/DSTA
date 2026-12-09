"""Generate a per-scene oracle export and compare all constrained endpoint edges."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from examples.profile_designs import DESIGNS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--openroad',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--designs',nargs='+',default=DESIGNS)
    p.add_argument('--reuse-export',action='store_true')
    p.add_argument('--engine-root',type=Path,default=Path.cwd())
    p.add_argument('--functional-only',action='store_true')
    args=p.parse_args()
    rows={}
    for name in args.designs:
        scenes=['BC','WC']
        if not args.functional_only and name.endswith('/scan'):
            scenes+=['TC_test','BC_test','WC_test']
        for scene in scenes:
            folder=Path('results')/name/'reference'
            folder.mkdir(parents=True,exist_ok=True)
            gold=(folder/(scene+'.round2.tsv')).resolve()
            if not args.reuse_export or not gold.exists():
                env=dict(os.environ,DSTA_DESIGN=name,DSTA_SCENE=scene,DSTA_ENDPOINT_REF=str(gold))
                subprocess.run([args.openroad,'-threads','4','-no_init','-exit','examples/native_design.tcl'],
                               env=env,check=True,stdout=subprocess.DEVNULL)
            command=[sys.executable,'-m','dsta','design','benchmarks/'+name,'--backend','native',
                     '--scene',scene,'--compare',str(gold)]
            proc=subprocess.run(command,cwd=args.engine_root,capture_output=True)
            if proc.returncode:
                raise RuntimeError(proc.stderr.decode())
            result=json.loads(proc.stdout)
            rows.setdefault(name,{})[scene]={k:result[k] for k in ('timing','comparison','runtime_seconds','launch_candidates')}
            args.output.write_text(json.dumps(rows,indent=2)+'\n')
            print(name,scene,flush=True)


if __name__=='__main__':
    main()
