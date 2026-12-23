"""Join round traces, checking fingerprints, cache invariants and OpenSTA coverage."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from .edit_sweep import opensta, SIDES
from .report import write
from .round_cases import SCENES, STATES, digest, layouts, target
from .round_sweep import ORDER, BACK

FIELDS = ('setup_wns', 'setup_tns', 'hold_wns', 'hold_tns',
          'setup_dload', 'hold_dload', 'setup_ddelay', 'hold_ddelay')


def read(path):
    return json.loads(path.read_text())


def oracle_rows(design, scene, data):
    rows, contributions = [], []
    with np.load(design/'rounds'/f'{scene}-pins.npz', allow_pickle=False) as pins:
        names = pins['names'].tolist()
        for step, m in enumerate(ORDER, 1):
            d = target(design, m)
            if digest(d/'input.def') != data['plan']['hashes'][str(m)]:
                raise ValueError(f'Changed DEF {d}')
            ref, edges = opensta(d, scene)
            check = data['checks'][str(m)]
            full = pins[f'full{m}']
            # Share storage only for exact array matches, tested in round_sweep.
            seq = pins[f'seq{m}'] if check['seq_slack_ps'] else full
            batch = pins[f'batch{m}'] if check['batch_slack_ps'] else full
            for h, side in enumerate(SIDES):
                rf = slice(2*h, 2*h+2)
                i, j = np.where(np.isfinite(full[:, rf]))
                values = edges[side]
                if len(i) != len(values) or not values:
                    raise ValueError(f'OpenSTA endpoint mismatch {d} {scene} {side}')
                sta = np.fromiter((values[names[k], int(a)] for k, a in zip(i, j)), float, len(i))
                reduced = np.zeros(len(names))
                np.minimum.at(reduced, i, sta)
                native = np.zeros(len(names))
                np.minimum.at(native, i, seq[:, rf][i,j])
                contributions.append((native, reduced))
                sta_wns, sta_tns = ref[side]
                wns, tns = check['full'][rf]
                diffs = [np.abs(x[:, rf][i,j]-sta) for x in (full, seq, batch)]
                worst = diffs[1].argmax()
                rows.append(dict(design=design.name, scene=scene, step=step, mask=m, check=side,
                                 edges=len(i), full_max_ps=diffs[0].max(), seq_max_ps=diffs[1].max(),
                                 batch_max_ps=diffs[2].max(), seq_mae_ps=diffs[1].mean(),
                                 worst_pin=names[i[worst]], rf=int(j[worst]),
                                 wns_ps=wns, sta_wns_ps=min(0.,sta_wns), wns_error_ps=abs(wns-min(0.,sta_wns)),
                                 tns_ps=tns, sta_tns_ps=sta_tns, tns_error_ps=abs(tns-sta_tns),
                                 tns_relative=abs(tns-sta_tns)/abs(sta_tns) if sta_tns else None,
                                 sta_pin_tns_ps=math.fsum(reduced), query_ms=ref['query_ms'],
                                 design_ms=ref['design_ms']))
    for k, r in enumerate(rows):
        prev = rows[k-2]
        r['delta_ps'] = r['tns_ps']-prev['tns_ps']
        # Pair pin contributions before summing: small local edits can
        # disappear when subtracting two multi-billion-ps totals.
        x, y = (a-b for a,b in zip(contributions[k], contributions[k-2]))
        r['sta_delta_ps'] = math.fsum(y)
        r['delta_error_ps'] = abs(r['delta_ps']-r['sta_delta_ps'])
        r['opposite_sign'] = r['sta_delta_ps']*r['delta_ps'] < 0.
        err = np.abs(x-y)
        worst = int(err.argmax())
        r.update(delta_pin_max_ps=err[worst], delta_pin=names[worst],
                 delta_pins_over_1ps=int((err>1.).sum()))
    return rows


def errors(row, key, values):
    # Absolute maxima across setup and hold. Timings are ps, loads ps/fF.
    a = np.asarray(values).reshape(-1, len(FIELDS))
    if not np.isfinite(a).all():
        raise ValueError(f'Nonfinite {key}')
    row[key+'_wns_ps'] = max(a[:,0].max(), a[:,2].max())
    row[key+'_tns_ps'] = max(a[:,1].max(), a[:,3].max())
    row[key+'_dload'] = a[:,4:6].max()
    row[key+'_ddelay'] = a[:,6:8].max()


def crosscheck(prefix, data):
    rounds = []
    history = data['history']
    if len(history) != 4*len(ORDER) or len(data['mixed']) != 9:
        raise ValueError(f'Missing cache probes {prefix}')
    cycles = [dict(zip(order, history[n*len(order):(n+1)*len(order)]))
              for n, order in enumerate([ORDER, BACK, ORDER, BACK])]
    for step, m in enumerate(ORDER, 1):
        r = data['checks'][str(m)]
        if not r['sparse'] or r['cold'] or not 0 <= r['groups'] <= r['total']:
            raise ValueError(f'Uncached scalar {prefix} {m}')
        row = dict(**prefix, step=step, mask=m, path=r['path'], cache_hit=r['hit'],
                   groups=r['groups'], total_groups=r['total'], full_check_ps=r['full_check_ps'],
                   seq_slack_ps=r['seq_slack_ps'], batch_slack_ps=r['batch_slack_ps'])
        for k in ('seq','first','replay','reorder'):
            errors(row, k, r[k])
        for n, cycle in enumerate(cycles, 1):
            errors(row, 'cycle'+str(n), cycle[m])
        rounds.append(row)
    return rounds


def timing(prefix, old, new, sta):
    row = dict(**prefix, old_build=old['build'], build=new['build'])
    for source, tag in ((old['stats'], 'old_'), (new['stats'], '')):
        for k in ('seq', 'batch', 'seq_sta', 'batch_sta', 'full', 'full_sta'):
            if tag and k.startswith('full'):
                continue
            rec = source[k]
            samples = rec['samples']
            if (not samples or any(x <= 0 or not math.isfinite(x) for x in samples)
                    or median(samples) != rec['ms']):
                raise ValueError(f'Invalid timing {prefix} {tag} {k}')
            row[tag+k+'_ms'] = rec['ms']
            if 'reverse' in rec:
                row[tag+k+'_reverse_ms'] = rec['reverse']
            if 'errors' in rec:
                errors(row, tag+k, rec['errors'])
                if k.endswith('_sta'):
                    del row[tag+k+'_dload'], row[tag+k+'_ddelay']
        row[tag+'hits'] = source['batch']['hits']
        row[tag+'cold'] = source['seq']['cold']
    for k in ('seq','batch','seq_sta','batch_sta','seq_reverse'):
        ref = 'full_reverse' if k.endswith('reverse') else 'full_sta' if k.endswith('sta') else 'full'
        row[k+'_vs_full'] = row[ref+'_ms']/row[k+'_ms']
        row[k+'_vs_old'] = row['old_'+k+'_ms']/row[k+'_ms']
    errors(row, 'mixed', new['mixed'])
    row['opensta_query_ms'] = sum(r['query_ms'] for r in sta[::2])/len(ORDER)
    row['opensta_design_ms'] = sum(r['design_ms'] for r in sta[::2])/len(ORDER)
    return row


def collect(work, out):
    plans, times, checks, accuracy = {}, [], [], []
    for design, sha in layouts(work, []):
        plan = read(design/'rounds/plan.json')
        if sha != plan['hashes']['0'] or digest(design/'input.def') != sha:
            raise ValueError(f'Stale plan {design}')
        plans[design.name] = plan
        for scene in SCENES:
            prefix = dict(design=design.name, scene=scene)
            old, new = [read(design/'rounds'/f'{scene}-{tag}.json') for tag in ('before','after')]
            if plan != old['plan'] or plan != new['plan']:
                raise ValueError(f'Mismatched edits {prefix}')
            rows = oracle_rows(design, scene, new)
            checks.extend(crosscheck(prefix, new))
            accuracy.extend(rows)
            times.append(timing(prefix, old, new, rows))
    if len({(r['old_build'],r['build']) for r in times}) != 1:
        raise ValueError('Inconsistent binaries')
    out.mkdir(parents=True, exist_ok=True)
    (out/'edits.json').write_text(json.dumps(plans, separators=(',',':'), sort_keys=True)+'\n')
    for name, rows in [('accuracy',accuracy), ('runtime',times), ('consistency',checks)]:
        for row in rows:
            for k, v in row.items():
                if isinstance(v, (float,np.floating)):
                    if not math.isfinite(v):
                        raise ValueError(f'Invalid {name} {k}')
                    row[k] = float(format(v, '.13g'))
        write(out/(name+'.csv'), rows)
    print('States', len(checks), 'endpoints', sum(r['edges'] for r in accuracy),
          'batches', Counter(r['path'] for r in checks), 'hits',sum(r['cache_hit'] for r in checks))
    for k in ('seq_sta','batch_sta','seq_reverse','seq','batch'):
        print(k, *(round(median(r[col] for r in times),5)
                   for col in ('old_'+k+'_ms',k+'_ms',k+'_vs_full',k+'_vs_old')))
    for side in SIDES:
        rows = [r for r in accuracy if r['check']==side]
        print(side, *(max(r[k] for r in rows) for k in ('seq_max_ps','wns_error_ps','tns_error_ps','delta_error_ps')))
    for table in (times, checks):
        for k in table[0]:
            if not k.startswith('old_') and k.endswith(('_ps','_ddelay','_dload')):
                peak = max(r[k] for r in table)
                if peak > 1.e-6:
                    raise ValueError(f'Review {k} = {peak}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    collect(args.work.resolve(), args.out)
