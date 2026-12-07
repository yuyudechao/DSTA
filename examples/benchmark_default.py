"""End-to-end default STA timing and endpoint verification on bundled designs."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter

from dsta.design_files import files
from dsta.endpoint_report import compare, digest

ROOT = Path(__file__).resolve().parents[1]


def measured(command, env=None):
    start = perf_counter()
    proc = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    elapsed = perf_counter() - start
    if proc.returncode:
        raise RuntimeError(f"{command} failed\n{proc.stdout[-1024:]}\n{proc.stderr[-2048:]}")
    return elapsed, proc.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--openroad', default='openroad')
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--output', type=Path, default=ROOT/'results/runtime/default.json')
    parser.add_argument('--design', help='measure one bundled design, for example aes/scan')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('repeats must be positive')
    executable = shutil.which(args.openroad)
    if not executable:
        parser.error(f'OpenROAD executable not found: {args.openroad}')
    oracle_binary = digest(Path(executable))
    result = {}
    manifests = list((ROOT/'benchmarks').rglob('benchmark.json'))
    if args.design:
        manifests = [p for p in manifests if str(p.parent.relative_to(ROOT/'benchmarks')) == args.design]
        if not manifests:
            parser.error(f'unknown design {args.design}')
        if args.output == ROOT/'results/runtime/default.json':
            args.output = ROOT/'results'/args.design/'TC.default.benchmark.json'
    for manifest in sorted(manifests, key=lambda p: (p.parent/'input.def').stat().st_size):
        design = manifest.parent
        name = str(design.relative_to(ROOT/'benchmarks'))
        folder = ROOT/'results'/name
        reference = folder/'reference/TC.default.tsv'
        predicted = folder/'TC.default.dsta.tsv'
        reference.parent.mkdir(parents=True, exist_ok=True)
        cli = [sys.executable, '-m', 'dsta', 'design', str(design)]
        oracle = [args.openroad, '-no_init', '-exit', 'examples/native_design.tcl']
        env = {k: v for k, v in os.environ.items() if not k.startswith('DSTA_')}
        env.update(DSTA_DESIGN=name, DSTA_SCENE='TC')
        net, sdc, rc, lefs, libs, platform = files(design, 'TC')
        meta = ['#dsta-reference-v1', 'TC', 'baseline', digest(net), digest(sdc)]
        marker = reference.with_suffix('.signature')
        # A placement oracle also depends on technology, included Tcl and the STA executable.
        inputs = [ROOT/'examples/native_design.tcl', design/'mcmm.tcl', rc,
                  platform/'lef/asap7_tech_1x_201209.lef', *lefs, *libs,
                  *sorted((platform/'util').glob('*.tcl')), *sorted((platform/'util').glob('*.sdc'))]
        signature = sha256(json.dumps([meta, oracle_binary, [digest(f) for f in inputs]]).encode()).hexdigest()
        if not reference.exists() or not marker.is_file() or marker.read_text().strip()!=signature:
            with tempfile.TemporaryDirectory(dir=reference.parent) as stage:
                target = Path(stage)/'reference.tsv'
                measured(oracle, dict(env, DSTA_ENDPOINT_REF=str(target)))
                target.replace(reference)
                marker.write_text(signature+'\n')
        _, raw = measured(cli+['--endpoints', str(predicted)])
        endpoint_run = json.loads(raw)
        if endpoint_run['state'] != 'independent':
            raise ValueError('Expected uncalibrated timing')
        (folder/'TC.default.dsta.json').write_text(json.dumps(endpoint_run, indent=2) + '\n')
        errors = compare(predicted, reference, meta)
        if any(stats['reference_only'] or stats['dsta_only'] for stats in errors.values()):
            raise ValueError(f'{name}: constrained endpoint edges differ from OpenSTA')
        with tempfile.TemporaryDirectory(dir=ROOT/'cache') as empty:
            first, raw = measured(cli+['--cache-dir', empty])
            first_run = json.loads(raw)
            if first_run['timing'] != endpoint_run['timing']:
                raise ValueError('Fresh technology import and endpoint export produced different slack')
            if first_run.get('technology_cache_hit') is not False:
                raise ValueError('Expected a fresh technology import')
        samples = {'dsta': [], 'opensta': []}
        for repeat in range(args.repeats):
            order = ('dsta','opensta') if repeat%2==0 else ('opensta','dsta')
            for engine in order:
                elapsed, raw = measured(cli if engine=='dsta' else oracle, None if engine=='dsta' else env)
                samples[engine].append(elapsed)
                if engine=='dsta':
                    summary = json.loads(raw)
                    if summary['timing'] != endpoint_run['timing']:
                        raise ValueError('Endpoint export and timed run produced different slack')
                    if not summary['technology_cache_hit'] or summary['cache_hit']:
                        raise ValueError('Expected reusable technology and a freshly built graph')
                else:
                    line = next(s for s in raw.splitlines() if s.startswith('DSTA_NATIVE '))
                    native = list(map(float,line.split()[2:]))
        medians = {k: statistics.median(v) for k,v in samples.items()}
        result[name] = dict(samples=samples, median_s=medians, first_import_s=first,
                            speedup=medians['opensta']/medians['dsta'], errors=errors,
                            dsta_timing=summary['timing'], opensta_wns_tns=native)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2)+'\n')
        print(name, medians, flush=True)


if __name__ == '__main__':
    main()
