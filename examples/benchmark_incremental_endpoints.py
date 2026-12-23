"""Compare a saved engine, current incremental queries and separately relinked full DEFs."""
import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from dsta.native_design import NativeSession, binary
from examples.benchmark_buffer_edits import CASES, compare, edits, write_trial


def session(name, **kw):
    return NativeSession(Path('benchmarks')/name.split('-')[0], cache_dir=Path('cache/graphs'), **kw)


def invoke(timer, kw, fmt, full=False):
    start = perf_counter()
    r = timer.evaluate(objective='tns' if fmt else None, gradient_format=fmt or 'indexed', full=full, **kw)
    elapsed = 1000*(perf_counter()-start)
    g = r.get('gradients', {})
    return r, dict(wall_ms=elapsed, reverse_ms=1000*r.get('reverse_sweep_seconds', 0.),
                   backward_ms=1000*r.get('backward_seconds', 0.),
                   endpoint_ms=1000*r.get('endpoint_seconds', 0.),
                   endpoints=r.get('evaluated_endpoint_pins', r.get('reverse_total_pins')),
                   groups_pins=r.get('reverse_endpoint_pins'),
                   export_bytes=sum(v.nbytes for v in g.values()),
                   net_rows=len(g.get('net_ids', [])), arc_rows=len(g.get('edge_ids', [])))


def measure(timer, edit, fmt, n, full=False):
    rows = []
    for i in range(n+1):
        out, r = invoke(timer, edit, fmt, full)
        if i:
            rows.append(r)
        del out
        if not full:
            invoke(timer, {}, fmt)
    return dict(median={k: median(r[k] for r in rows) for k in rows[0] if rows[0][k] is not None},
                samples=rows)


def check_baseline(path, trial, save):
    g = trial['gradients']
    if save:
        np.savez(path, **g)
        return {}
    with np.load(path) as ref:
        errors = {}
        for k, v in g.items():
            if k.endswith('_ids'):
                np.testing.assert_array_equal(v, ref[k])
            else:
                np.testing.assert_allclose(v, ref[k], rtol=0, atol=1e-8)
                errors[k] = float(np.max(np.abs(v-ref[k]), initial=0.))
        return errors


def verify_delta(timer, edit, baseline):
    # Rebuild the sparse result by overwriting changed coordinates, including zeroes.
    timer.evaluate(objective='tns', gradient_format='indexed')
    values = [dict(), dict()]
    version = None
    stats = []
    for changes, ref in [({}, baseline[0]), (edit, baseline[1]), ({}, baseline[0])]:
        result = timer.evaluate(**changes, objective='tns', gradient_format='delta')
        g = result['gradients']
        if result['gradient_reset']:
            values = [dict(), dict()]
        else:
            assert result['gradient_base_version'] == version
        version = result['gradient_version']
        diff = {}
        with np.load(ref) as expected:
            for table, (ids, field) in zip(values, [('net_ids', 'dload'), ('edge_ids', 'ddelay')]):
                for i, a, b in zip(g[ids], g['setup_'+field], g['hold_'+field]):
                    if a or b:
                        table[i] = (a, b)
                    else:
                        table.pop(i, None)
                np.testing.assert_array_equal(sorted(table), expected[ids])
                for h, check in enumerate(('setup', 'hold')):
                    key = check+'_'+field
                    v = np.array([table[i][h] for i in expected[ids]])
                    np.testing.assert_allclose(v, expected[key], rtol=0, atol=1e-8)
                    diff[key] = float(np.max(np.abs(v-expected[key]), initial=0.))
        stats.append(dict(reset=result['gradient_reset'], error=diff))
    return stats


def run(name, args, before):
    save = args.baseline
    edit = edits(name)['both' if name != 'aes-leaf-clock' else 'insert']
    timer = session(name)
    out, first = invoke(timer, {}, 'indexed')
    row = dict(first=first, timing=out['timing'])
    snapshots = [args.snapshots/(name+'-'+k+'.npz') for k in ('original', 'edited')]
    row['base_gradient_error'] = check_baseline(snapshots[0], out, save)
    del out
    row['forward'] = measure(timer, edit, None, args.repeats)
    row['indexed'] = measure(timer, edit, 'indexed', args.repeats)
    if not save:
        row['delta'] = measure(timer, edit, 'delta', args.repeats)
        row['delta_checks'] = verify_delta(timer, edit, snapshots)
    trial = timer.evaluate(**edit, objective='tns', diagnostics=True, gradient_format='indexed')
    row['edited_timing'] = trial['timing']
    row['endpoint_states'] = list(trial['endpoint_states'])
    row['edited_gradient_error'] = check_baseline(snapshots[1], trial, save)
    if save:
        return row
    for k in ['timing', 'edited_timing', 'endpoint_states']:
        assert row[k] == before[k], (name, k)
    del trial
    named = timer.evaluate(**edit, objective='tns', diagnostics=True)
    del timer
    # Only one graph lives on the GPU at a time, including for CoralNPU.
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/'edited.def'
        design = Path('benchmarks')/name.split('-')[0]
        write_trial((design/'input.def').read_text(), name, edit, path)
        fresh = session(name, buffer_capacity=0, def_path=path)
        ref, row['first_full'] = invoke(fresh, {}, 'indexed', True)
        del ref
        row['full_error'] = compare(named, fresh.evaluate(objective='tns', diagnostics=True, full=True))
        del named
        for key, fmt in [('full_forward', None), ('full_indexed', 'indexed')]:
            row[key] = measure(fresh, {}, fmt, args.repeats, True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', action='store_true', help='write reference snapshots using the old engine')
    p.add_argument('--snapshots', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--designs', nargs='+', choices=CASES, default=['aes', 'jpeg', 'nyuzi', 'coralnpu'])
    p.add_argument('--repeats', type=int, default=5)
    args = p.parse_args()
    if args.repeats < 1:
        p.error('--repeats must be positive')
    args.snapshots.mkdir(exist_ok=True, parents=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    manifest = args.snapshots/'baseline.json'
    before = {} if args.baseline else json.loads(manifest.read_text())
    data = {'native': binary().name, 'repeats': args.repeats}
    for name in args.designs:
        row = data[name] = run(name, args, before.get(name))
        encoded = json.dumps(data, indent=2, allow_nan=False)+'\n'
        args.output.write_text(encoded)
        if args.baseline:
            manifest.write_text(encoded)
        print(name, {k: round(v['median']['wall_ms'], 3) for k, v in row.items()
                     if isinstance(v, dict) and 'median' in v}, flush=True)


if __name__ == '__main__':
    main()
