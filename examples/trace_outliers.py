"""Replay the worst setup/hold RF edges with expanded OpenSTA paths and native arc diagnostics."""
import argparse
import gzip
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--measurements',type=Path,required=True)
    p.add_argument('--designs',nargs='+',required=True)
    p.add_argument('--openroad',required=True)
    p.add_argument('--threads',type=int)
    p.add_argument('--scene',default='TC')
    p.add_argument('--extra-pins',nargs='*',default=[])
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    data=json.loads(args.measurements.read_text())
    for name in args.designs:
        design=data[name]
        errors=design['errors'] if args.scene=='TC' and 'errors' in design else design[args.scene]['comparison']
        env=dict(os.environ,DSTA_DESIGN=name,DSTA_SCENE=args.scene)
        for h in ('setup','hold'):
            env['DSTA_TRACE_PIN_'+h]=errors[h]['worst_pin']
            env['DSTA_TRACE_RF_'+h]=str(errors[h]['worst_rf'])
        threads=['-threads',str(args.threads)] if args.threads else []
        raw=subprocess.check_output([args.openroad,*threads,'-no_init','-exit','examples/trace_endpoint.tcl'],env=env,text=True)
        raw=raw[raw.index('DSTA_TRACE setup'):].rstrip()+'\n'
        key=name.replace('/','-') + ('' if args.scene=='TC' else '-'+args.scene)
        (args.out/(key+'.txt')).write_text(raw)
        # DEF escapes bracketed instance subscripts. Macro terminal/port names can be unescaped.
        pins=set(args.extra_pins)|{errors[h]['worst_pin'] for h in errors}
        for m in re.finditer(r'^.*?\s[\^v]\s+(\S+)\s+\(',raw,re.M):
            pin=m.group(1)
            pins.add(pin)
            instance,sep,terminal=pin.partition('/')
            if sep: pins.add(instance.replace('[',r'\[').replace(']',r'\]')+sep+terminal)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'pins'
            path.write_text('\n'.join(sorted(pins)))
            info=json.loads(subprocess.check_output([sys.executable,'-m','dsta','design','benchmarks/'+name,
                                                      '--scene',args.scene,'--trace-pins',str(path)]))
        with gzip.open(args.out/(key+'.json.gz'),'wt') as f:
            json.dump(info['trace'],f,separators=(',',':'),allow_nan=False)
        print(name,len(info['trace']),flush=True)

if __name__=='__main__':
    main()
