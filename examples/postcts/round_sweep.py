"""Time and check consecutive scalar edits and independent candidate batches."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import traceback

import numpy as np

from dsta.native_design import NativeSession, binary
from .round_cases import STATES, SCENES, layouts, edits, digest, target

TNS = dict(objective='tns', gradient_format='indexed')
INC = dict(**TNS, reverse='gpu_incremental')
FULL = dict(**TNS, reverse='resident', full=True)
ORDER = STATES[1:]+(0,)
BACK = STATES[:0:-1]+(0,)
AXES = [('net_ids', 'dload'), ('edge_ids', 'ddelay')]


def gradient_errors(a, b):
    out = []
    for key, axis in AXES:
        ia, ib = a[key], b[key]
        n = int(max(ia.max(initial=0), ib.max(initial=0)))+1
        for side in ('setup', 'hold'):
            k = side+'_'+axis
            diff = np.zeros(n)
            diff[ia] = a[k]
            diff[ib] -= b[k]
            out.append(float(np.max(np.abs(diff))))
    return out


def metrics(r):
    return np.array([r['timing'][h][k] for h in ('setup','hold') for k in ('wns_ps','tns_ps')])


def error(r, ref):
    return [*np.abs(metrics(r)-metrics(ref)), *gradient_errors(r['gradients'], ref['gradients'])]


def session(design, scene):
    return NativeSession(design, scene=scene, buffer_capacity=2, allow_wide_cones=True)


def benchmark(timer, trials, sequence, repeats, refs, batch, grad):
    opts = (TNS if batch else INC) if grad else {}
    rows, elapsed, reverse = None, [], []
    trial = [trials[m] for m in sequence]
    timer.evaluate(**(INC if grad else {}))
    errors = np.zeros(8)
    for i in range(repeats+1):
        rows = None
        start = perf_counter()
        if batch:
            rows = timer.evaluate_batch(trial, batch_size=4, **opts)
        else:
            rows = [timer.evaluate(**x, **opts) for x in trial]
        ms = 1000*(perf_counter()-start)/len(sequence)
        if i:
            elapsed.append(ms)
            if not batch and grad:
                reverse.append(1000*sum(r['backward_seconds'] for r in rows)/len(sequence))
        if grad and i == repeats:
            for m, r in zip(sequence, rows):
                errors = np.maximum(errors, error(r, refs[m]))
        else:
            for m, r in zip(sequence, rows):
                errors[:4] = np.maximum(errors[:4], np.abs(metrics(r)-metrics(refs[m])))
    stats = dict(ms=median(elapsed), samples=elapsed, errors=errors.tolist())
    if reverse:
        stats['reverse'] = median(reverse)
        stats['cold'] = sum(r['tns_cache_initialized'] for r in rows)
    if batch:
        stats['paths'] = dict(Counter(r['batch_path'] for r in rows))
        stats['hits'] = sum(r['candidate_cache_hit'] for r in rows)
    return stats


def full_reference(timer, trials, repeats):
    stats = {}
    for grad in (False, True):
        opts = FULL if grad else dict(full=True)
        timer.evaluate(**opts)
        elapsed, reverse = [], []
        for _ in range(repeats):
            rows = None
            start = perf_counter()
            rows = {m:timer.evaluate(**trials[m], **opts) for m in ORDER}
            elapsed.append(1000*(perf_counter()-start)/len(ORDER))
            if grad:
                reverse.append(1000*sum(r['backward_seconds'] for r in rows.values())/len(ORDER))
        stats['full' if grad else 'full_sta'] = dict(ms=median(elapsed), samples=elapsed)
        if grad:
            stats['full']['reverse'] = median(reverse)
    return rows, stats


def measure(design, scene, trials, repeats, compare_full):
    timer = session(design, scene)
    refs, stats = full_reference(timer, trials, repeats if compare_full else 1)
    for batch in (False, True):
        for grad in (False, True):
            key = ('batch' if batch else 'seq')+('' if grad else '_sta')
            stats[key] = benchmark(timer, trials, ORDER, repeats, refs, batch, grad)
    return stats, refs


def slacks(row, names):
    pins = row['endpoint_slack_ps']
    if len(pins) != len(names):
        raise ValueError('Endpoint set changed')
    return np.asarray([pins[key] for key in names])


def max_slack(a, b):
    mask = np.isfinite(a)
    if np.isnan(a).any() or not np.array_equal(mask, np.isfinite(b)):
        raise ValueError('Finite endpoint mask changed')
    return float(np.max(np.abs(a[mask]-b[mask])))


def apply_delta(state, row, ref, reset):
    """Rebuild the consumer snapshot. Check retired IDs as well as active IDs."""
    if reset:
        state.clear()
    changes = row['gradients']
    errors = []
    for key, axis in AXES:
        ids = changes[key]
        base = ref['gradients']
        n = max(int(ids.max(initial=0)), int(base[key].max(initial=0)))+1
        for side in ('setup', 'hold'):
            k = side+'_'+axis
            values = state.get(k)
            if values is None:
                values = np.zeros(n)
            if len(values) < n:
                values = np.pad(values, (0, n-len(values)))
            values[ids] = changes[k]
            state[k] = values
            diff = values.copy()
            diff[base[key]] -= base[k]
            errors.append(float(np.max(np.abs(diff))))
    return [*np.abs(metrics(row)-metrics(ref)), *errors]


def validate(design, scene, trials, refs):
    # The full resident pullback and the scalar/batch overlays use the same
    # stable coordinate IDs. OpenSTA separately reads materialized target DEFs.
    timer = session(design, scene)
    names, expected, checks = None, {}, {}
    for m in ORDER:
        r = timer.evaluate(**trials[m], full=True, diagnostics=True)
        if names is None:
            names = list(r['endpoint_slack_ps'])
        expected[m] = slacks(r, names)
        checks[m] = dict(full=metrics(refs[m]).tolist(), full_check_ps=max(abs(metrics(r)-metrics(refs[m]))))
    del timer
    timer = session(design, scene)
    timer.evaluate(**INC)
    snapshots = {}
    for m in ORDER:
        r = timer.evaluate(**trials[m], diagnostics=True, **INC)
        x = slacks(r, names)
        e = max_slack(x, expected[m])
        if e:
            snapshots[f'seq{m}'] = x
        checks[m].update(seq=error(r, refs[m]), seq_slack_ps=e, cold=r['tns_cache_initialized'],
                         sparse=r['sparse_update'], groups=r['gpu_updated_groups'], total=r['gpu_total_groups'])
    # No scalar query between these submissions. The second must use the
    # same nominal state, even after a fallback on a preceding clock row.
    for kind, order, width in [('first', ORDER, 4), ('replay', ORDER, 4), ('reorder', BACK, 5)]:
        batch = timer.evaluate_batch([trials[m] for m in order], batch_size=width,
                                     diagnostics=kind=='replay', **TNS)
        for m, r in zip(order, batch):
            checks[m][kind] = error(r, refs[m])
            if kind=='replay':
                x = slacks(r, names)
                e = max_slack(x, expected[m])
                if e:
                    snapshots[f'batch{m}'] = x
                checks[m].update(batch_slack_ps=e, path=r['batch_path'], hit=r['candidate_cache_hit'])
        del batch
    path = design/'rounds'/f'{scene}-pins.npz'
    np.savez(path, names=np.asarray(names), **{f'full{m}':v for m,v in expected.items()}, **snapshots)
    # Every step is relative to the previous edit. Alternate directions,
    # and interleave score-only calls so the dirty-group union spans steps.
    state = {}
    version = None
    history = []
    delta = dict(INC, gradient_format='delta')
    for cycle, order in enumerate((ORDER, BACK, ORDER, BACK)):
        for j, m in enumerate(order):
            if cycle >= 2 and j % 4 == 1:
                timer.evaluate(**trials[order[j+1]])
            r = timer.evaluate(**trials[m], **delta)
            reset = r['gradient_reset']
            if reset != (version is None) or r['gradient_base_version'] != (version or 0):
                raise ValueError('Broken consumer version chain')
            version = r['gradient_version']
            if not r['sparse_update'] or r['tns_cache_initialized']:
                raise ValueError('Incremental sequence unexpectedly reinitialized')
            history.append(apply_delta(state, r, refs[m], reset))
    # Enter from a non-nominal overlay, repeat a candidate across chunk
    # boundaries, then resume the consumer. Batch replacements are absolute
    # with respect to nominal and must never be chained to each other.
    timer.evaluate(**trials[31], **delta)
    mixed = (3, 5, 31, 3, 0, 17, 4, 31)
    batch = timer.evaluate_batch([trials[m] for m in mixed], batch_size=3,
                                 objective='tns', gradient_format='delta')
    independent = []
    for m, r in zip(mixed, batch):
        apply_delta(state, refs[0], refs[0], True)
        independent.append(apply_delta(state, r, refs[m], False))
    nominal = timer.evaluate(**delta)
    if not nominal['gradient_reset'] or nominal['gradient_base_version']:
        raise ValueError('Missing reset after batch')
    independent.append(apply_delta(state, nominal, refs[0], True))
    return dict(checks=checks, history=history, mixed=independent)


def run(design, scene, repeats, baseline):
    folder = design/'rounds'
    plan = json.loads((folder/'plan.json').read_text())
    trials = {m: edits(plan, m) for m in STATES}
    for m in STATES:
        if digest(target(design,m)/'input.def') != plan['hashes'][str(m)]:
            raise ValueError('Stale target DEF')
    version = 'before' if baseline else 'after'
    stats, refs = measure(design, scene, trials, repeats, not baseline)
    data = dict(build=binary().name, stats=stats, plan=plan)
    if not baseline:
        data.update(validate(design, scene, trials, refs))
    (folder/f'{scene}-{version}.json').write_text(json.dumps(data, allow_nan=False))
    print(design.name, scene, version, *(round(stats[k]['ms'],3) for k in ['seq','batch','full']),
          'max', max(max(s['errors']) for s in stats.values() if 'errors' in s), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('names', nargs='*')
    p.add_argument('--scene', choices=SCENES, default='TC')
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--baseline', action='store_true')
    args = p.parse_args()
    if args.repeats < 1:
        p.error('repeats must be positive')
    failures = []
    for d, sha in layouts(args.work.resolve(), args.names):
        try:
            if digest(d/'input.def') != sha:
                raise ValueError('Stale base DEF')
            run(d, args.scene, args.repeats, args.baseline)
        except Exception:
            traceback.print_exc()
            failures.append(d.name)
    if failures:
        raise SystemExit('Failed: '+' '.join(failures))


if __name__ == '__main__':
    main()
