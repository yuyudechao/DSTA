"""TC changing candidate sets, independent relink and long GPU cache stress."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from .edit_sweep import keyed, timing_diff
from .round_cases import STATES, edits, layouts, target, digest
from .round_sweep import (ORDER, TNS, INC, FULL, session, error, max_slack,
                          slacks, binary)
from .round_report import errors, read
from .report import write

LONG = ('s27', 's13207', 's1423', 's9234_1', 's641')


def neighbors(mask):
    return [m for m in STATES if (mask ^ m).bit_count() == 1]


def relink(design, trial):
    # Use physical names because deleting a DEF record renumbers subsequent IDs.
    timer = session(design, 'TC')
    timer.evaluate(**INC)
    live = timer.evaluate(**trial, objective='tns', reverse='gpu_incremental', diagnostics=True)
    del timer
    fresh = session(target(design,31), 'TC')
    ref = fresh.evaluate(full=True, objective='tns', reverse='resident', diagnostics=True)
    del fresh
    names = list(ref['endpoint_slack_ps'])
    row = dict(relink_ps=timing_diff(live['timing'], ref['timing']),
               relink_slack_ps=max_slack(slacks(live,names), slacks(ref,names)))
    for axis in ('dload','ddelay'):
        a, b = keyed(live, axis), keyed(ref, axis)
        row['relink_'+axis] = max((abs(a.get(k,(0.,0.))[h]-b.get(k,(0.,0.))[h])
                                  for k in a.keys() | b.keys() for h in (0,1)), default=0.)
        del a, b
    return row


def stress(timer, trials, refs, name):
    rng = random.Random(27)
    start = timer.evaluate(**INC)
    blocks, current = [], 0
    payloads = {0: start['gpu_group_payload_bytes']}
    for n in range(16):
        peak = np.zeros(8)
        counts = Counter()
        peak_bytes = max_change = 0
        for _ in range(64):
            nxt = rng.choice(neighbors(current))
            r = timer.evaluate(**trials[nxt], **INC)
            if not r['sparse_update'] or r['tns_cache_initialized']:
                raise ValueError('Uncached step in random walk')
            peak = np.maximum(peak, error(r, refs[nxt]))
            counts[current ^ nxt] += 1
            size = r['gpu_group_payload_bytes']
            peak_bytes = max(peak_bytes, size)
            max_change = max(max_change, abs(size-payloads.setdefault(nxt, size)))
            current = nxt
        row = dict(design=name, steps=64*(n+1), mask=current, size=counts[1]+counts[16],
                   split=counts[2]+counts[8], bypass=counts[4],
                   peak_payload_bytes=peak_bytes, revisit_change_bytes=max_change)
        errors(row, 'walk', peak)
        blocks.append(row)
    restored = timer.evaluate(**INC)
    return blocks, error(restored, start)


def run(design, sha):
    folder = design/'rounds'
    plan = read(folder/'plan.json')
    if digest(design/'input.def') != sha or digest(target(design,31)/'input.def') != plan['hashes']['31']:
        raise ValueError('Stale DEF')
    trials = {m: edits(plan, m) for m in STATES}
    result = dict(design=design.name, build=binary().name, **relink(design, trials[31]))
    ref = session(design, 'TC')
    refs = {m:ref.evaluate(**trials[m], **FULL) for m in ORDER}
    del ref
    timer = session(design, 'TC')
    timer.evaluate(**INC)
    current, rows = 0, []
    for step, chosen in enumerate(ORDER, 1):
        # Include the incumbent. Advance along the closed route independent
        # of which candidate wins, so the same edits are tested on every layout.
        masks = [current, *neighbors(current)]
        if chosen not in masks:
            raise ValueError('Invalid transition')
        trials_here = [trials[m] for m in masks]
        start = perf_counter()
        batch = timer.evaluate_batch(trials_here, batch_size=4, **TNS)
        elapsed = 1.e3*(perf_counter()-start)
        if len(batch) != len(masks):
            raise ValueError('Incomplete batch')
        accepted = timer.evaluate(**trials[chosen], **INC)
        row = dict(design=design.name, step=step, start=current, chosen=chosen,
                   masks=' '.join(map(str,masks)), count=len(masks), batch_ms=elapsed,
                   fused=sum(r['batch_path']=='fused' for r in batch))
        errors(row, 'proposal', [error(r,refs[m]) for r,m in zip(batch,masks)])
        errors(row, 'apply', error(accepted,refs[chosen]))
        errors(row, 'selected', error(accepted,batch[masks.index(chosen)]))
        rows.append(row)
        current = chosen
    walks = []
    if design.name in LONG:
        walks, restore = stress(timer, trials, refs, design.name)
        errors(result, 'restore', restore)
    payload = dict(plan=plan, checks=result, rounds=rows, walks=walks)
    (folder/'walk.json').write_text(json.dumps(payload, allow_nan=False))
    print(design.name, result, max(r['proposal_dload'] for r in rows), flush=True)


def collect(work, out):
    checks, rounds, walks = [], [], []
    for d, _ in layouts(work, []):
        raw = read(d/'rounds/walk.json')
        if (raw['plan'] != read(d/'rounds/plan.json') or len(raw['rounds']) != len(STATES)
                or len(raw['walks']) != (16 if d.name in LONG else 0)):
            raise ValueError(f'Stale walk {d.name}')
        check = raw['checks']
        for k in ('wns_ps','tns_ps','dload','ddelay'):
            check.setdefault('restore_'+k, None)
        checks.append(check)
        rounds.extend(raw['rounds'])
        walks.extend(raw['walks'])
    if len({r['build'] for r in checks}) != 1:
        raise ValueError('Inconsistent binaries')
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [('relink',checks),('proposals',rounds),('walk',walks)]:
        write(out/(name+'.csv'), rows)
        for r in rows:
            if any(v is not None and (not math.isfinite(v) or v > 1.e-6)
                   for k,v in r.items() if k.endswith(('_ps','_dload','_ddelay'))):
                raise ValueError(f'Review {r}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('names', nargs='*')
    p.add_argument('--collect', type=Path)
    args = p.parse_args()
    if args.collect:
        collect(args.work.resolve(),args.collect)
    else:
        for d, sha in layouts(args.work.resolve(), args.names):
            run(d,sha)
