"""Check the completeness and consistency of edit replays, then publish compact tables."""
import argparse
from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path
from statistics import median

from dsta.endpoint_report import digest
from dsta.native_design import extension, inputs
from .edit_cases import KINDS, layouts
from .edit_sweep import SIDES, session, keyed, opensta
from .report import write

SCENES = ('TC', 'BC', 'WC')


def read(path):
    return json.loads(path.read_text())


@lru_cache(maxsize=4)
def reduced_tns(design, scene):
    # An ECO delta can be much smaller than one ULP of the design TNS.
    # Keep the original OpenSTA summaries and independently sum per-pin
    # endpoint values before subtracting the two totals.
    ref, pins = opensta(design, scene)
    totals = {}
    for side, slacks in pins.items():
        by_pin = {}
        for (pin, _), slack in slacks.items():
            by_pin[pin] = min(by_pin.get(pin, 0.), slack)
        totals[side] = math.fsum(by_pin.values())
    return ref, totals


def tied_group(target, scene, probe):
    """Test a parallel RF bundle only when a central difference hits a kink."""
    src, fr, dst, to, ordinal = probe['key']
    net, _, rc, tech, cfg, _, _ = inputs(target, scene, 4, Path('cache/graphs'))
    cfg.update(trace_pins={src, dst}, share_clock=True, graph_slew=True, electrical='edge')
    trace = extension().run(str(net), tech, cfg, rc, 4, 16, 0, '')['trace']
    arcs = [r for r in trace if r.get('src') == src and r['dst'] == dst and r['from_rf'] == fr
            and r['rf'] == to and r['phase'] == 0]
    if len(arcs) <= 1:
        return {}
    side = probe['side']
    field = 'late_delay' if side == 'setup' else 'early_delay'
    value = arcs[ordinal][field]
    ids = [r['arc'] for r in arcs if r[field] == value]
    if len(ids) < 2:
        return {}
    timer = session(target, scene)
    base = timer.evaluate(full=True, objective='tns', reverse='resident', diagnostics=True)
    named = keyed(base, 'ddelay')
    if named[tuple(probe['key'])][2] != arcs[ordinal]['arc']:
        raise ValueError('Trace and gradient use different parallel arc indices')
    predicted = sum(v[SIDES.index(side)] for v in named.values() if v[2] in ids)
    def tns(step):
        result = timer.evaluate(full=True, edge_delays={i: step for i in ids})
        return result['timing'][side]['tns_ps']
    step = probe['slopes'][0]['step']
    joint = (tns(step)-tns(-step))/(2*step)
    return dict(tied_arcs=len(ids), tied_delay_ps=value, joint_gradient=predicted, joint_fd=joint)


def smaller_step(target, scene, probe):
    # A wide stencil can switch the critical edge of just one among
    # thousands of contributing pins. Repeat the probe at h/10, pairing
    # per-pin TNS contributions before reduction to limit cancellation.
    h = SIDES.index(probe['side'])
    timer = session(target, scene)
    step = probe['slopes'][-1]['step']*.1
    key = probe['key']
    if probe['axis'] == 'ddelay':
        full = timer.evaluate(full=True, objective='tns', reverse='resident', diagnostics=True)
        key = keyed(full, 'ddelay')[tuple(key)][2]
        del full

    def endpoint_tns(delta):
        edit = dict(loads={key: delta}) if probe['axis'] == 'dload' else dict(edge_delays={key: delta})
        pins = timer.evaluate(full=True, diagnostics=True, **edit)['endpoint_slack_ps']
        return {p: min(0., x[2*h], x[2*h+1]) for p, x in pins.items()}
    plus, minus = endpoint_tns(step), endpoint_tns(-step)
    return math.fsum(x-minus[p] for p, x in plus.items())/(2*step)


def fd_row(prefix, target, probe):
    slope = probe['slopes'][-1]
    inc = probe['incremental']
    diff = abs(inc-slope['central'])
    scale = max(1., abs(inc), abs(slope['central']))
    lower, upper = sorted((slope['forward'], slope['backward']))
    gap = max(0., lower-inc, inc-upper)
    status = 'smooth'
    tie = {}
    if diff/scale > 1.e-4:
        if probe['axis'] == 'ddelay' and gap/scale <= 1.e-4:
            tie = tied_group(target, prefix['scene'], probe)
        status = ('tied' if tie and abs(tie['joint_gradient']-tie['joint_fd'])/scale <= 1.e-4
                  else 'review')
    refined = None
    if status == 'smooth' and (diff > .1 or diff/scale > 1.e-5):
        refined = smaller_step(target, prefix['scene'], probe)
    return dict(**prefix, check=probe['side'], axis=probe['axis'], local=probe['local'],
                coordinate=json.dumps(probe['key'], separators=(',', ':')), incremental=inc,
                full=probe['full'], **slope, abs_error=diff, scaled_error=diff/scale,
                refinements=len(probe['slopes'])-1, status=status, one_sided_gap=gap,
                central_h_over_10=refined, refined_abs_error=None if refined is None else abs(inc-refined),
                **{k: tie.get(k) for k in ('tied_arcs', 'tied_delay_ps', 'joint_gradient', 'joint_fd')})


def timing(prefix, row, mode):
    inc, full = row['inc'], row['full']
    times = dict(**prefix, mode=mode, build=row['build'], opensta_query_ms=row['query_ms'],
                 opensta_design_ms=row['design_ms'], undo_error_ps=row['undo_ps'])
    for name, values in [('inc', inc), ('full', full)]:
        for k, v in values.items():
            if k.endswith('_samples'):
                if not v or not all(x > 0 and math.isfinite(x) for x in v) or median(v) != values[k[:-8]+'_ms']:
                    raise ValueError(f'Inconsistent timing for {prefix} {mode} {k}')
                v = json.dumps([round(x, 6) for x in v], separators=(',', ':'))
            times[name+'_'+k] = v
    for k in ('sta', 'total', 'backward'):
        times[k+'_speedup'] = full[k+'_ms']/inc[k+'_ms']
    return times


def collect(work, out):
    plans, times, accuracy, fd = {}, [], [], []
    for design, fingerprint in layouts(work, []):
        plan = read(design/'edits.json')
        if plan['hashes']['base'] != fingerprint:
            raise ValueError(design.name)
        for name, sha in plan['hashes'].items():
            if digest((design if name == 'base' else design/name)/'input.def') != sha:
                raise ValueError(f'Stale DEF for {design.name} {name}')
        plans[design.name] = plan
        for scene in SCENES:
            for edit in KINDS:
                prefix = dict(design=design.name, scene=scene, edit=edit,
                              net_type=plan['use'] if edit == 'bypass' else 'SIGNAL')
                folder = design/scene
                auto = read(folder/f'edit-{edit}.json')
                paths = [('default', auto)]
                if not auto['inc']['sparse_update'] or not auto['inc']['sta_sparse']:
                    paths.append(('wide', read(folder/f'wide-{edit}.json')))
                for mode, row in paths:
                    if (row['plan'] != plan or row['design'] != design.name or
                            row['scene'] != scene or row['edit'] != edit):
                        raise ValueError(f'Inconsistent result for {prefix}')
                    times.append(timing(prefix, row, mode))
                mode, selected = paths[-1]
                if not (selected['inc']['sta_sparse'] and selected['inc']['sparse_update']
                        and not selected['inc']['tns_cache_initialized']):
                    raise ValueError(f'Missing incremental pass for {prefix}')
                start = design/'insert' if edit == 'delete' else design
                target = design if edit == 'delete' else design/edit
                before, before_tns = reduced_tns(start, scene)
                after, after_tns = reduced_tns(target, scene)
                for side in SIDES:
                    c = selected['checks'][side]
                    if (c['sta_tns_ps'] != after[side][1] or
                            c['delta_sta_tns_ps'] != after[side][1]-before[side][1]):
                        raise ValueError(f'Stale OpenSTA reference for {prefix}')
                    reduced = after_tns[side]-before_tns[side]
                    gradients = {k: v for k, v in selected['gradients'].items() if k.startswith(side+'_')}
                    default = auto['checks'][side]
                    accuracy.append(dict(**prefix, mode=mode, check=side, **c,
                                         **{k[len(side)+1:]: v for k, v in gradients.items()},
                                         sta_reduced_tns_ps=after_tns[side],
                                         delta_sta_reduced_tns_ps=reduced,
                                         delta_reduced_error_ps=abs(c['delta_inc_tns_ps']-reduced),
                                         default_full_ps=default['inc_full_ps'],
                                         default_full_tns_ps=default['inc_full_tns_ps'],
                                         default_full_dload=auto['gradients'][side+'_dload'],
                                         default_full_ddelay=auto['gradients'][side+'_ddelay']))
                probes = selected['fd']
                expected = {(s, axis) for s in SIDES for axis in ('dload', 'ddelay')
                            if selected['gradients'][s+'_'+axis+'_count'] > 0}
                if {(p['side'], p['axis']) for p in probes} != expected:
                    raise ValueError(f'Incomplete FD coverage for {prefix}')
                fd.extend(fd_row(prefix, target, p) for p in probes)
    sdf = []
    for item in read(work/'iopath.json'):
        for h, side in enumerate(SIDES):
            x, y = item['gradient'][h], item['central'][h]
            sdf.append(dict(design=item['design'], edit=item['edit'], scene='TC', check=side,
                            inst=item['inst'], master=item['master'], src=item['src'], dst=item['dst'],
                            step_ps=item['step'], plus_tns_ps=item['plus'][h], minus_tns_ps=item['minus'][h],
                            incremental=x, opensta_fd=y, abs_error=abs(x-y), scaled_error=abs(x-y)/max(1., abs(x))))
    out.mkdir(parents=True, exist_ok=True)
    (out/'edits.json').write_text(json.dumps(plans, indent=2, sort_keys=True)+'\n')
    for name, rows in [('accuracy', accuracy), ('runtime', times), ('fd', fd), ('opensta_fd', sdf)]:
        for r in rows:
            if any(isinstance(v, float) and not math.isfinite(v) for v in r.values()):
                raise ValueError(f'Nonfinite {name} measurement')
        write(out/(name+'.csv'), rows)
    return times, accuracy, fd, sdf


def summary(times, rows, fd, sdf):
    print(len(rows)//2, 'edits,', sum(r['compared'] for r in rows), 'endpoint pairs')
    print('Timing rows', Counter(t['mode'] for t in times))
    for mode in ['actual', 'default']:
        selected = [r for r in times if (r['mode'] == 'default' if mode == 'default' else
                                         r['inc_sparse_update'] and r['inc_sta_sparse'])]
        for edit in [*KINDS, 'all']:
            cases = [r for r in selected if edit == 'all' or r['edit'] == edit]
            keys = ('inc_sta_ms', 'full_sta_ms', 'sta_speedup', 'inc_backward_ms', 'full_backward_ms',
                    'backward_speedup', 'inc_total_ms', 'full_total_ms', 'total_speedup', 'opensta_query_ms')
            print(mode, edit, 'partial groups', sum(t['inc_incremental_reverse'] for t in cases),
                  *(round(median(t[k] for t in cases), 4) for k in keys))
    for k in ('inc_full_ps', 'inc_full_tns_ps', 'dload', 'ddelay', 'inc_sta_max_ps', 'inc_sta_tns_ps',
              'delta_error_tns_ps', 'delta_reduced_error_ps'):
        worst = max(rows, key=lambda r: r[k])
        print(k, worst[k], worst['design'], worst['scene'], worst['edit'], worst['check'])
    print('FD', Counter(r['status'] for r in fd), 'smooth max',
          max(r['scaled_error'] for r in fd if r['status'] == 'smooth'))
    print('SDF', len(sdf), 'max', max(r['scaled_error'] for r in sdf))
    if any(r['status'] == 'review' for r in fd):
        raise ValueError('Review finite differences in fd.csv')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    summary(*collect(args.work.resolve(), args.out))
