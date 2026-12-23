"""Post-CTS endpoint and summary comparison with OpenROAD's embedded OpenSTA."""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from dsta.endpoint_report import compare, digest
from dsta import native_design
from dsta.native_design import binary, extension, inputs

# e6796ca (the pre-sweep implementation) used a literal CLI default.
DEFAULT_CANDIDATES = getattr(native_design, 'DEFAULT_CANDIDATES', 8)

ORACLE = Path(__file__).resolve().parents[1]/'native_design.tcl'


def oracle(design, scene, folder):
    folder.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith('DSTA_')}
    env.update(DSTA_SCENE=scene, DSTA_DESIGN=str(design), DSTA_ENDPOINT_REF=str(folder/'ref.tsv'))
    run = subprocess.run(['openroad', '-no_init', '-threads', '4', '-exit', ORACLE],
                         env=env, capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError(run.stdout[-1000:]+run.stderr[-1000:])
    line = next(x for x in run.stdout.splitlines() if x.startswith('DSTA_NATIVE '))
    seconds, ws, ts, wh, th = map(float, line.split()[1:])
    elapsed = float(re.search(r'DSTA_DESIGN_SECONDS (\S+)', run.stdout)[1])
    ref = dict(setup=[ws,ts], hold=[wh,th], query_ms=seconds*1000, design_ms=elapsed*1000,
               cells=int(re.search(r'Created (\d+) components', run.stdout)[1]))
    (folder/'ref.json').write_text(json.dumps(ref))


def check(design, scene, folder, repeats, baseline=False):
    ref = json.loads((folder/'ref.json').read_text())
    net, sdc, rc, tech, cfg, _, _ = inputs(design, scene, 4, Path('cache/graphs'))
    cfg.update(share_clock=True, graph_slew=True, electrical='edge')
    def run(path=''):
        return extension().run(str(net), tech, cfg, rc, 4, DEFAULT_CANDIDATES, 0, str(path))
    meta = ['#dsta-reference-v1', scene, 'baseline', digest(net), digest(sdc)]
    with TemporaryDirectory(dir=folder) as temp:
        predicted = Path(temp)/'slacks.tsv'
        exported = run(predicted)
        errors = compare(predicted, folder/'ref.tsv', meta)
    samples, propagation = [], []
    for _ in range(repeats):
        start = perf_counter()
        result = run()
        samples.append((perf_counter()-start)*1000)
        propagation.append(result['propagate_and_gradient_seconds']*1000)
        if result['timing'] != exported['timing']:
            raise ValueError('Timed and exported timing differ')
    row = dict(scene=scene, name=design.name, build=binary().name, def_sha256=meta[3], sdc_sha256=meta[4],
               opensta=ref, design_ms=statistics.median(samples), propagate_ms=statistics.median(propagation),
               samples_ms=samples, timing=result['timing'], errors=errors)
    for h in ['setup','hold']:
        stats = errors[h]
        val = result['timing'][h]
        stats['wns_ps'] = abs(val['wns_ps']-min(0.,ref[h][0]))
        stats['tns_ps'] = abs(val['tns_ps']-ref[h][1])
        stats['tns_relative'] = stats['tns_ps']/abs(ref[h][1]) if ref[h][1] else None
        print(design.name, scene, h, 'WNS TNS MAE MAX missing',
              *(round(stats[k],5) for k in ['wns_ps','tns_ps','mae_ps','max_ps']),
              stats['reference_only'],stats['dsta_only'],flush=True)
    target = folder/('before.json' if baseline else 'result.json')
    target.write_text(json.dumps(row, allow_nan=False))


def wall(design, scene, folder, engine, repeats):
    """Fresh processes, including technology load but excluding endpoint export."""
    env = {k: v for k, v in os.environ.items() if not k.startswith('DSTA_')}
    env.update(DSTA_DESIGN=str(design), DSTA_SCENE=scene)
    native = engine == 'dsta'
    if native:
        cmd = [sys.executable, '-m', 'dsta', 'design', str(design), '--scene', scene, '--workers', '4']
    else:
        cmd = ['openroad', '-no_init', '-threads', '4', '-exit', ORACLE]
    samples, metrics = [], []
    for _ in range(repeats):
        start = perf_counter()
        raw = subprocess.check_output(cmd, env=env, text=True)
        samples.append((perf_counter()-start)*1000)
        if native:
            summary = json.loads(raw)
            if not summary['technology_cache_hit'] or summary['state'] != 'independent':
                raise ValueError('Warm the technology cache before timing')
            metrics.append([summary['timing'][h][k] for h in ['setup','hold'] for k in ['wns_ps','tns_ps']])
        else:
            line = next(x for x in raw.splitlines() if x.startswith('DSTA_NATIVE '))
            metrics.append(list(map(float,line.split()[2:])))
    measurement = dict(samples_ms=samples, metrics=metrics)
    if native:
        measurement['build'] = binary().name
    (folder/(engine+'.json')).write_text(json.dumps(measurement, allow_nan=False))
    print(design.name, engine, statistics.median(samples), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('names', nargs='*')
    p.add_argument('--scene', default='TC', choices=['TC','BC','WC'])
    p.add_argument('--stage', choices=['oracle','check','both','opensta','dsta','baseline'], default='both')
    p.add_argument('--repeats', type=int, default=5)
    args = p.parse_args()
    if args.repeats < 1:
        p.error('--repeats must be positive')
    designs = args.work.resolve()/'designs'
    cases = args.names or sorted(d.name for d in designs.iterdir() if (d/'benchmark.json').is_file())
    failures = []
    for name in cases:
        design = designs/name
        folder = design/args.scene
        try:
            if args.stage in ('dsta','opensta'):
                wall(design, args.scene, folder, args.stage, args.repeats)
                continue
            if args.stage not in ('check','baseline'):
                oracle(design, args.scene, folder)
            if args.stage != 'oracle':
                check(design, args.scene, folder, args.repeats, args.stage == 'baseline')
        except Exception as exc:
            failures.append(name)
            print(name, repr(exc),flush=True)
    if failures:
        raise SystemExit('Failed: '+' '.join(failures))


if __name__ == '__main__':
    main()
