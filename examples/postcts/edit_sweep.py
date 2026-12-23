"""Measure actual edits and validate against relinked DEFs and embedded OpenSTA."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter
import traceback

import numpy as np

from dsta.endpoint_report import digest, read_slacks
from dsta.native_design import NativeSession, binary
from .edit_cases import KINDS, layouts

SIDES = ('setup', 'hold')
METRICS = ('wns_ps', 'tns_ps')


def session(design, scene, wide=False):
    return NativeSession(design, scene=scene, buffer_capacity=1, allow_wide_cones=wide)


def wall(timer, edit, incremental, gradient, repeats):
    """Time base -> edit. Exclude undo, first call, diagnostics and file I/O."""
    opts = dict(full=not incremental)
    if gradient:
        opts.update(objective='tns', reverse='gpu_incremental' if incremental else 'resident',
                    gradient_format='indexed')
    samples, backward = [], []
    for i in range(repeats+1):
        if incremental:
            timer.evaluate(**opts)
        start = perf_counter()
        result = timer.evaluate(**opts, **edit)
        elapsed = 1000*(perf_counter()-start)
        if i:
            samples.append(elapsed)
            if gradient:
                backward.append(1000*result['backward_seconds'])
        if i < repeats:
            del result
    return result, samples, backward


def timing_diff(a, b):
    return max(abs(a[s][k]-b[s][k]) for s in SIDES for k in METRICS)


def index_error(a, b):
    # Timed indexed export and untimed named diagnostic export, same session.
    error = 0.
    for axis, ids in [('dload', 'net_ids'), ('ddelay', 'edge_ids')]:
        ij = np.union1d(a[ids], b[ids])
        for side in SIDES:
            k = side+'_'+axis
            diff = np.zeros(len(ij))
            for sign, g in [(1, a), (-1, b)]:
                diff[np.searchsorted(ij, g[ids])] += sign*np.asarray(g[k])
            if not np.isfinite(diff).all():
                raise ValueError('Nonfinite gradient')
            error = max(error, float(np.max(np.abs(diff), initial=0.)))
    return error


def evaluate(timer, edit, incremental, repeats):
    fwd, sta_ms, _ = wall(timer, edit, incremental, False, repeats)
    timed, total_ms, backward_ms = wall(timer, edit, incremental, True, repeats)
    opts = dict(objective='tns', reverse='gpu_incremental' if incremental else 'resident')
    if incremental:
        timer.evaluate(**opts, gradient_format='indexed')
    check = timer.evaluate(**edit, **opts, diagnostics=True, full=not incremental)
    stats = dict(sta_ms=median(sta_ms), total_ms=median(total_ms), backward_ms=median(backward_ms),
                 sta_samples=sta_ms, total_samples=total_ms, backward_samples=backward_ms,
                 export_error=index_error(check['gradients'], timed['gradients']),
                 timed_ps=max(timing_diff(x['timing'], check['timing']) for x in (fwd, timed)))
    if incremental:
        for k in ('sparse_update', 'scheduled_rf_pins', 'evaluated_endpoint_pins', 'total_endpoint_pins',
                  'incremental_reverse', 'tns_cache_initialized', 'gpu_updated_groups', 'gpu_total_groups'):
            stats[k] = timed[k]
        stats['sta_sparse'] = fwd['sparse_update']
    return check, stats


def keyed(result, axis):
    g = result['gradients']
    keys = (g['net_names'] if axis == 'dload' else
            zip(g['src_pin'], g['src_rf'], g['dst_pin'], g['dst_rf'], result['parallel_arc_index']))
    rows = {key: (a, b, int(i)) for key, a, b, i in
            zip(keys, g['setup_'+axis], g['hold_'+axis], g['net_ids' if axis == 'dload' else 'edge_ids'])}
    if len(rows) != len(g['setup_'+axis]):
        raise ValueError('Nonunique sparse coordinate')
    return rows


def finite_difference(timer, axis, key, row, h, base):
    """Perturb a named coordinate of the independently linked graph."""
    step = 1.e-4 if axis == 'dload' else 1.e-3
    side = SIDES[h]
    # Use paired endpoint differences if the total is large enough for
    # subtracting two rounded totals to lose useful digits.
    paired = abs(base['timing'][side]['tns_ps']) > 1.e7

    def value(delta):
        edit = dict(loads={key: delta}) if axis == 'dload' else dict(edge_delays={row[2]: delta})
        result = timer.evaluate(full=True, diagnostics=paired, **edit)
        if not paired:
            return result['timing'][side]['tns_ps']-base['timing'][side]['tns_ps']
        original = base['endpoint_slack_ps']
        def tns(x):
            return min(0., x[2*h], x[2*h+1])
        return math.fsum(tns(v)-tns(original[p]) for p, v in result['endpoint_slack_ps'].items())

    probes = []
    for _ in range(4):
        plus, minus = value(step), value(-step)
        center = (plus-minus)/(2*step)
        forward, backward = plus/step, -minus/step
        probes.append(dict(step=step, central=center, forward=forward, backward=backward))
        # Refinement depends only on the two finite slopes.
        if abs(forward-backward) <= 2.e-4*max(1., abs(center)):
            break
        step *= .1
    return probes


def gradients(timer, inc, full, touched):
    totals, probes = {}, []
    for axis in ('dload', 'ddelay'):
        left, right = keyed(inc, axis), keyed(full, axis)
        keys = list(left.keys() | right.keys())
        for h, side in enumerate(SIDES):
            diff = [abs(left.get(k, (0., 0.))[h]-right.get(k, (0., 0.))[h]) for k in keys]
            totals[side+'_'+axis] = max(diff, default=0.)
            totals[side+'_'+axis+'_count'] = sum(left.get(k, (0., 0.))[h] != 0. or
                                                  right.get(k, (0., 0.))[h] != 0. for k in keys)
            if not any(v[h] for v in right.values()):
                if full['timing'][side]['tns_ps'] and axis == 'ddelay':
                    raise ValueError('No active delay derivative for violating objective')
                continue
            # Prefer coordinates at the actual edit. Probe a high-sensitivity
            # active coordinate when the edit does not lie on a violating path.
            def rank(k):
                local = k in touched if axis == 'dload' else any(
                    p.rpartition('/')[0] in touched for p in (k[0], k[2]))
                return local, abs(right[k][h]), k
            key = max((k for k in right if right[k][h]), key=rank)
            slopes = finite_difference(timer, axis, key, right[key], h, full)
            probes.append(dict(side=side, axis=axis, key=key, local=rank(key)[0],
                               incremental=left.get(key, (0., 0.))[h], full=right[key][h], slopes=slopes))
    return totals, probes


def opensta(design, scene):
    folder = design/scene
    ref = json.loads((folder/'ref.json').read_text())
    meta = ['#dsta-reference-v1', scene, 'baseline', digest(design/'input.def'),
            digest(design/'sdc'/f'{scene}.sdc')]
    return ref, read_slacks(folder/'ref.tsv', meta)


def endpoints(result, h):
    return {(pin, rf): v[2*h+rf] for pin, v in result['endpoint_slack_ps'].items()
            for rf in (0, 1) if math.isfinite(v[2*h+rf])}


def compare(inc, full, oracle, initial, before):
    for k in ('pins', 'nets', 'rf_arcs', 'endpoint_pins'):
        if inc[k] != full[k]:
            raise ValueError(f'{k} differs after relink')
    ref, pins = oracle
    checks = {}
    for h, side in enumerate(SIDES):
        a, b, r = endpoints(inc, h), endpoints(full, h), pins[side]
        if not a or a.keys() != b.keys() or a.keys() != r.keys():
            raise ValueError(f'{side} endpoint mismatch {len(a)}, {len(b)}, {len(r)}')
        worst = max(a, key=lambda k: abs(a[k]-r[k]))
        err = np.array([abs(a[k]-r[k]) for k in a])
        row = dict(compared=len(a), inc_full_ps=max(abs(a[k]-b[k]) for k in a),
                   inc_sta_mae_ps=float(err.mean()), inc_sta_p99_ps=float(np.quantile(err, .99)),
                   inc_sta_max_ps=float(err.max()), full_sta_max_ps=max(abs(b[k]-r[k]) for k in b),
                   worst_pin=worst[0], rf=worst[1], worst_inc_ps=a[worst], worst_sta_ps=r[worst])
        for i, k in enumerate(METRICS):
            x, y = inc['timing'][side][k], full['timing'][side][k]
            z = min(0., ref[side][i])
            dx, dz = x-initial[side][k], z-min(0., before[side][i])
            row.update({'inc_'+k: x, 'full_'+k: y, 'sta_'+k: z, 'inc_full_'+k: abs(x-y),
                        'inc_sta_'+k: abs(x-z), 'delta_inc_'+k: dx, 'delta_sta_'+k: dz,
                        'delta_error_'+k: abs(dx-dz)})
        checks[side] = row
    return checks


def sweep(design, scene, repeats, kinds, replay_wide=False):
    plan = json.loads((design/'edits.json').read_text())
    for name, key in plan['hashes'].items():
        if digest((design if name == 'base' else design/name)/'input.def') != key:
            raise ValueError('Stale plan')
    for kind in kinds:
        prefix = 'wide' if replay_wide else 'edit'
        if replay_wide:
            original = json.loads((design/scene/f'edit-{kind}.json').read_text())
            if original['plan'] != plan:
                raise ValueError('Plan changed before replay')
            if original['inc']['sparse_update'] and original['inc']['sta_sparse']:
                continue
        start = design/'insert' if kind == 'delete' else design
        target = design if kind == 'delete' else design/kind
        touched = dict(size=[plan['size_net'], *plan['size']['resizes']],
                       insert=['dsta_split', 'dsta_buf', plan['insert']['insert_buffers'][0]['net']],
                       bypass=[plan['source'], *plan['bypass']['delete_buffers']],
                       delete=[plan['insert']['insert_buffers'][0]['net']])[kind]
        before = json.loads((start/scene/'ref.json').read_text())
        oracle = opensta(target, scene)
        timer = session(start, scene, replay_wide)
        initial = timer.evaluate()['timing']
        inc, adaptive = evaluate(timer, plan[kind], True, repeats)
        if replay_wide and (not adaptive['sparse_update'] or not adaptive['sta_sparse']
                            or adaptive['tns_cache_initialized']):
            raise ValueError('Wide replay left the incremental path')
        restored = timer.evaluate(objective='tns', reverse='gpu_incremental', gradient_format='indexed')
        undo_ps = timing_diff(restored['timing'], initial)
        del timer, restored
        fresh = session(target, scene)
        full, dense = evaluate(fresh, {}, False, repeats)
        checks = compare(inc, full, oracle, initial, before)
        errors, fd = gradients(fresh, inc, full, touched)
        stats = oracle[0]
        del fresh, inc, full, oracle
        row = dict(design=design.name, scene=scene, edit=kind, build=binary().name,
                   plan=plan, inc=adaptive, full=dense, checks=checks, gradients=errors, fd=fd,
                   undo_ps=undo_ps, query_ms=stats['query_ms'], design_ms=stats['design_ms'])
        (design/scene/f'{prefix}-{kind}.json').write_text(json.dumps(row, allow_nan=False))
        print(design.name, scene, kind, 'ms', *(round(x['total_ms'], 3) for x in [adaptive, dense]),
              'max ps', max(c['inc_full_ps'] for c in checks.values()), 'gradient',
              max(v for k, v in errors.items() if not k.endswith('_count')), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('names', nargs='*')
    p.add_argument('--scene', choices=['TC','BC','WC'], default='TC')
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--replay-wide', action='store_true',
                   help='Retest adaptive fallbacks with the one-third cutoff disabled')
    p.add_argument('--edits', choices=KINDS, nargs='+', default=KINDS)
    args = p.parse_args()
    if args.repeats < 1:
        p.error('repeats must be positive')
    failures = []
    for design, _ in layouts(args.work.resolve(), args.names):
        try:
            sweep(design, args.scene, args.repeats, args.edits, args.replay_wide)
        except Exception:
            failures.append(design.name)
            traceback.print_exc()
    if failures:
        raise SystemExit('Failed: '+' '.join(failures))


if __name__ == '__main__':
    main()
