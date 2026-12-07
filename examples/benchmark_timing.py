"""Run fresh-process, single-corner DSTA/OpenSTA comparisons on the bundled designs."""
import argparse
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from statistics import median
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]


def measure(engine, design, args, env):
    if engine.startswith('DSTA'):
        cmd = [sys.executable,'-m','dsta','design',f'benchmarks/{design}','--scene',args.scene,
               '--workers',str(args.workers),'--calibration',f'results/{design}/{args.scene}.layers.json']
        cmd += ['--device',args.device]
        if args.compare_candidates:
            cmd += ['--candidates',engine.rsplit('_',1)[1]]
        if engine.startswith('DSTA_raw'):
            cmd.append('--no-cache')
    else:
        cmd = [args.openroad,'-no_init','-exit','-threads',str(args.workers),'examples/native_design.tcl']
    start = perf_counter()
    result = subprocess.run(cmd,cwd=ROOT,env=dict(env,DSTA_DESIGN=design,DSTA_SCENE=args.scene),
                            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    elapsed = perf_counter()-start
    if result.returncode:
        raise RuntimeError(f'{cmd} exited {result.returncode}\n{result.stdout}')
    if engine.startswith('DSTA'):
        obj = json.loads(result.stdout)
        if args.compare_candidates and args.device.startswith('cuda'):
            requested = int(engine.rsplit('_',1)[1])
            if obj['kernel']!='cuda_fused' or obj['launch_candidates']!=requested:
                raise RuntimeError('Expected fused CUDA inference at the requested candidate count')
        timing, inner = obj['timing'],obj['propagate_and_gradient_seconds']
    else:
        line = next(s for s in result.stdout.splitlines() if s.startswith('DSTA_NATIVE '))
        inner,sw,st,hw,ht = map(float,line.split()[1:])
        timing = dict(setup=dict(wns_ps=min(sw,0.),tns_ps=st),hold=dict(wns_ps=min(hw,0.),tns_ps=ht))
    row = dict(wall_s=elapsed,analysis_s=inner,timing=timing)
    if engine.startswith('DSTA'):
        row['launch_candidates'] = obj['launch_candidates']
        row.update({k:obj[k] for k in ('read_seconds','build_seconds','timer_setup_seconds','cache_hit','device','kernel')})
        if engine.startswith('DSTA_raw') and row['cache_hit']:
            raise RuntimeError('Unexpected graph cache on raw-input run')
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--openroad',default=os.environ.get('OPENROAD_EXE','openroad'))
    p.add_argument('--scene',default='TC',choices=('TC','BC','WC'))
    p.add_argument('--device',default='auto')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--output',type=Path)
    p.add_argument('--compare-candidates',action='store_true',help='pair single- and four-launch runs on the same GPU')
    a = p.parse_args()
    if a.output is None:
        suffix = 'candidates-e2e' if a.compare_candidates else 'k4'
        a.output = ROOT/'results/runtime'/f'{a.scene}.{suffix}.json'
    allowed = sorted(os.sched_getaffinity(0))
    if not 1<=a.workers<=len(allowed) or a.repeats<1:
        p.error('invalid workers or repeats for this host')
    cpus = allowed[:a.workers]
    os.sched_setaffinity(0,cpus)
    env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1')
    for k in ('DSTA_LAYER_REF','DSTA_ENDPOINT_REF','DSTA_TRIAL'):
        env.pop(k,None)
    native = subprocess.check_output([a.openroad,'-version'],text=True).strip()
    cpu = re.search(r'^model name\s*:\s*(.+)',Path('/proc/cpuinfo').read_text(),re.M)
    import torch
    import numpy
    report = dict(scene=a.scene,workers=a.workers,affinity=cpus,cpu=cpu[1],system=platform.platform(),
                  python=platform.python_version(),torch=torch.__version__,numpy=numpy.__version__,
                  openroad=native,gpu=torch.cuda.get_device_name(torch.device(a.device) if a.device.startswith('cuda') else None) if a.device!='cpu' and torch.cuda.is_available() else None,
                  cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  repeats=a.repeats,warmups_per_engine=1,designs={})
    for design in ('aes','jpeg'):
        engines = ['DSTA_raw','OpenSTA','DSTA_cached']
        if a.compare_candidates:
            engines = ['DSTA_raw_1','DSTA_raw_4','OpenSTA','DSTA_cached_1','DSTA_cached_4']
        samples = {engine:[] for engine in engines}
        for index in range(a.repeats+1):
            for engine in engines if index%2==0 else engines[::-1]:
                run = measure(engine,design,a,env)
                print(f'{design} {engine} {index}: wall {run["wall_s"]:.3f} s, STA {run["analysis_s"]:.3f} s',flush=True)
                if index:
                    if engine.startswith('DSTA_cached') and not run['cache_hit']:
                        raise RuntimeError('Graph cache unavailable after warmup')
                    samples[engine].append(run)
        report['designs'][design] = {engine:dict(runs=rows,median={
            k:median(r[k] for r in rows) for k in ('wall_s','analysis_s')}) for engine,rows in samples.items()}
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
