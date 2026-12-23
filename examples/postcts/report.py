"""Validate measurements and write compact CSVs. No raw layouts or pin dumps are copied."""
import argparse
import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

from dsta.endpoint_report import digest

SIDES = ('setup', 'hold')


def read(folder, name):
    return json.loads((folder/f'{name}.json').read_text())


def write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def accuracy(name, scene, side, ref, timing, stats):
    if (not stats['compared'] or stats['reference_only'] or stats['dsta_only']
            or stats['compared'] != timing['endpoint_edges']):
        raise ValueError(f'{name} {scene} {side} incomplete endpoint coverage')
    wns, tns = min(0., ref[0]), ref[1]
    row = dict(design=name, scene=scene, check=side, opensta_worst_ps=ref[0],
               opensta_wns_ps=wns, opensta_tns_ps=tns, dsta_wns_ps=timing['wns_ps'],
               dsta_tns_ps=timing['tns_ps'], wns_error_ps=abs(timing['wns_ps']-wns),
               tns_error_ps=abs(timing['tns_ps']-tns))
    row['tns_relative'] = row['tns_error_ps']/abs(tns) if tns else None
    for key in ('compared', 'reference_only', 'dsta_only', 'mae_ps', 'p95_ps', 'p99_ps', 'max_ps',
                'worst_pin', 'worst_rf', 'worst_dsta_ps', 'worst_reference_ps'):
        row[key] = stats[key]
    if any(isinstance(x, float) and not isfinite(x) for x in row.values()):
        raise ValueError(f'{name} {scene} {side} non-finite metric')
    return row


def wall(folder, engine, result, ref):
    sample = read(folder, engine)
    if engine == 'dsta':
        if sample['build'] != result['build']:
            raise ValueError(f'{folder} stale DSTA executable')
        expected = [result['timing'][s][k] for s in SIDES for k in ('wns_ps', 'tns_ps')]
    else:
        expected = [x for s in SIDES for x in ref[s]]
    times = sample['samples_ms']
    if not times or len(times) != len(sample['metrics']) or any(not 0 < t < float('inf') for t in times):
        raise ValueError(f'{folder} invalid timing samples')
    for metrics in sample['metrics']:
        if len(metrics) != 4 or not all(isclose(a, b, abs_tol=1e-6, rel_tol=1e-12)
                                       for a, b in zip(metrics, expected)):
            raise ValueError(f'{folder} {engine} timed run diverged from export')
    return times


def collect(work, out, baseline):
    checks, runtimes, walls, layouts = [], [], [], []
    builds, old_builds = set(), set()
    for path in sorted((work/'designs').glob('*/benchmark.json')):
        case = read(path.parent, 'benchmark')
        name = path.parent.name
        fingerprint = digest(path.parent/case['input_def'])
        cells = read(path.parent/'TC', 'ref')['cells']
        layouts.append(dict(design=name, cells=cells, **{k: case[k] for k in
                            ('source', 'top', 'clock', 'period', 'roots', 'sinks', 'buffers')},
                            def_sha256=fingerprint))
        for scene in case['corners']:
            folder = path.parent/scene
            ref, run = read(folder, 'ref'), read(folder, 'result')
            old = read(folder, 'before') if baseline else None
            builds.add(run['build'])
            if old:
                old_builds.add(old['build'])
            sdc = digest(path.parent/'sdc'/f'{scene}.sdc')
            for r in [run, old] if old else [run]:
                if (r['opensta'] != ref or r['scene'] != scene or ref['cells'] != cells
                        or r['def_sha256'] != fingerprint or r['sdc_sha256'] != sdc
                        or r['design_ms'] != median(r['samples_ms'])):
                    raise ValueError(f'{folder} inconsistent inputs or stale timing results')
            for side in SIDES:
                row = accuracy(name, scene, side, ref[side], run['timing'][side], run['errors'][side])
                if old:
                    prior = accuracy(name, scene, side, ref[side], old['timing'][side], old['errors'][side])
                    for key in ('wns_error_ps', 'tns_error_ps', 'mae_ps', 'p99_ps', 'max_ps'):
                        row['before_'+key] = prior[key]
                checks.append(row)
            runtimes.append(dict(design=name, scene=scene, opensta_design_ms=ref['design_ms'],
                                 dsta_design_ms=run['design_ms'], opensta_query_ms=ref['query_ms'],
                                 dsta_propagate_ms=run['propagate_ms'], dsta_samples_ms=json.dumps(run['samples_ms']),
                                 sdc_sha256=sdc))
            if scene == 'TC':
                sta, dsta = [wall(folder, e, run, ref) for e in ('opensta', 'dsta')]
                walls.append(dict(design=name, cells=cells, opensta_ms=median(sta), dsta_ms=median(dsta),
                                  speedup=median(sta)/median(dsta), opensta_samples_ms=json.dumps(sta),
                                  dsta_samples_ms=json.dumps(dsta)))
    if len(builds) != 1 or (baseline and (len(old_builds) != 1 or builds == old_builds)):
        raise ValueError(f'Check executable versions: {builds} vs {old_builds}')
    out.mkdir(parents=True, exist_ok=True)
    for filename, rows in [('layouts', layouts), ('accuracy', checks), ('runtime', runtimes), ('wall_tc', walls)]:
        write(out/(filename+'.csv'), rows)
    print(len(layouts), 'layouts,', len(runtimes), 'scenarios,', sum(r['compared'] for r in checks),
          'endpoint comparisons, builds', builds, old_builds)
    for side in SIDES:
        rows = [r for r in checks if r['check'] == side]
        print(side, 'weighted MAE', sum(r['mae_ps']*r['compared'] for r in rows)/sum(r['compared'] for r in rows))
        for k in ('wns_error_ps', 'tns_error_ps', 'tns_relative', 'max_ps', 'p99_ps'):
            worst = max(rows, key=lambda r: r[k] or 0)
            print(k, worst[k], worst['design'], worst['scene'])
    print('TC process medians (ms), median ratio, ratio of totals',
          *(median(r[k] for r in walls) for k in ['opensta_ms', 'dsta_ms', 'speedup']),
          sum(r['opensta_ms'] for r in walls)/sum(r['dsta_ms'] for r in walls))


def bundled(folder, out):
    rows = []
    for path in sorted(folder.glob('*.final.json')):
        name = path.name.removesuffix('.final.json')
        result = json.loads(path.read_text())
        lines = (folder/(name+'.log')).read_text().splitlines()
        metrics = next(x for x in lines if x.startswith('DSTA_NATIVE ')).split()[2:]
        for i, side in enumerate(SIDES):
            ref = list(map(float, metrics[2*i:2*i+2]))
            rows.append(accuracy(name, 'TC', side, ref, result['timing'][side], result['comparison'][side]))
    write(out/'ispd_tc.csv', rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--baseline', action='store_true', help='Include before.json from the previous build')
    p.add_argument('--bundled', type=Path, help='Optional directory of ISPD TC regression logs')
    args = p.parse_args()
    collect(args.work, args.out, args.baseline)
    if args.bundled:
        bundled(args.bundled, args.out)
