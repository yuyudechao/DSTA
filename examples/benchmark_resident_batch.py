"""Measure independent trials and TNS pullbacks against a saved build and full STA."""
import argparse
from collections import Counter
import gc
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from dsta.native_design import NativeSession, binary
from examples.benchmark_buffer_edits import edits, write_trial, compare


CELLS = dict(aes='_25505_', jpeg='_068785_', nyuzi='_423923_', coralnpu='_1879988_')


def trials(name):
    sizing = [dict(resizes={CELLS[name]: f'INVx{size}_ASAP7_75t_R'}) for size in (2, 4, 8)]
    base = edits(name)
    buf = base['insert']['insert_buffers'][0]
    x, y = buf['position']
    buffers = [dict(insert_buffers=[dict(buf, position=(x+dx, y+dy))])
               for dx in (-432, -216, 0, 216) for dy in (0, 270)]
    combined = [{**sizing[i % len(sizing)], **buffers[i], **base['delete']} for i in range(4)]
    return sizing + buffers + [base['delete']] + combined


def session(name, **kwargs):
    return NativeSession(Path('benchmarks')/name, cache_dir=Path('cache/graphs'), **kwargs)


def measure(fn, repeats, count, last=None):
    first = None
    samples = []
    for i in range(1+repeats):
        t = perf_counter()
        out = fn()
        elapsed = 1000*(perf_counter()-t)/count
        row = [elapsed] + [1000*sum(r.get(k, 0.) for r in out)/count
                           for k in ('backward_seconds', 'reverse_sweep_seconds')]
        if i:
            samples.append(row)
        else:
            first = row
        if last is not None and i == repeats:
            last.extend(out)
        del out
    return dict(zip(['wall_ms', 'backward_ms', 'sweep_ms'], map(median, zip(*samples))),
                warmup_ms=first, samples_ms=samples)


def score(row):
    return [row['timing'][check][key] for check in ('setup', 'hold') for key in ('tns_ps', 'wns_ps')]


def check_scores(rows, ref):
    vals = np.array([score(r) for r in rows])
    err = np.max(abs(vals-np.array(ref)), axis=0)
    np.testing.assert_allclose(vals, ref, atol=1e-7, rtol=0.)
    order = lambda x: sorted(range(len(x)), key=lambda i: (sum(x[i][::2]), *x[i]))
    assert order(vals) == order(ref)
    return dict(max_ps=err.tolist(), order=order(vals))


def gradient_error(a, b):
    out = {}
    for axis, ids in [('dload', 'net_ids'), ('ddelay', 'edge_ids')]:
        ij = np.union1d(a[ids], b[ids])
        for side in ('setup', 'hold'):
            k = side+'_'+axis
            diff = np.zeros(len(ij))
            for sign, g in [(1, a), (-1, b)]:
                diff[np.searchsorted(ij, g[ids])] += sign*g[k]
            out[k] = float(np.max(np.abs(diff), initial=0.))
            assert out[k] < 1.e-6, out
    return out


def validate_sequence(name):
    """Run all trials consecutively on GPU before any host-tape query."""
    timer = session(name)
    changes = trials(name)
    batch = timer.evaluate_batch(changes)
    opts = dict(objective='tns', gradient_format='indexed')
    resident = [timer.evaluate(**e, **opts, reverse='resident') for e in changes]
    errors = []
    for edit, row, result in zip(changes, batch, resident):
        assert result['downloaded_rf_pins'] == 0
        full = timer.evaluate(**edit, **opts, reverse='cpu', full=True)
        assert row['timing'] == result['timing'] == full['timing']
        errors.append(gradient_error(result['gradients'], full['gradients']))
    return errors


def chunk_sweep(name, repeats=5):
    """Hold the edit list fixed and vary only the number of simultaneous cones."""
    timer = session(name)
    changes = trials(name)
    expected = [score(timer.evaluate(**e)) for e in changes]
    rows = {}
    for chunk in (1, 2, 4, 8, 16):
        def batch():
            return timer.evaluate_batch(changes, batch_size=chunk)
        last = []
        rows[chunk] = measure(batch, repeats, len(changes), last)
        check_scores(last, expected)
    return rows


def shortlist(changes):
    return [changes[i] for i in (0, 5, 11, 13)]


def relink(name):
    """Only one graph may fit on the GPU. Keep named host results between builds."""
    short = shortlist(trials(name))
    kw = dict(objective='tns', diagnostics=True)
    timer = session(name)
    actual = [timer.evaluate(**edit, reverse='resident', **kw) for edit in short]
    del timer
    gc.collect()
    errors = []
    with TemporaryDirectory() as folder:
        text = (Path('benchmarks')/name/'input.def').read_text()
        for edit, row in zip(short, actual):
            trial = text
            for inst, master in edit.get('resizes', {}).items():
                target = f'- {inst} INVx1_ASAP7_75t_R '
                assert target in trial
                trial = trial.replace(target, f'- {inst} {master} ')
            path = Path(folder)/'trial.def'
            write_trial(trial, name, edit, path)
            fresh = session(name, def_path=path, buffer_capacity=0)
            expected = fresh.evaluate(**kw, reverse='cpu', full=True)
            errors.append(compare(row, expected))
            del fresh, expected
            gc.collect()
    return errors


def run(name, args, ref):
    changes = trials(name)
    short = shortlist(changes)
    timer = session(name)
    out = dict(build=binary().name, trials=len(changes))
    timer.evaluate()
    def sequence(seq, **kw):
        return [timer.evaluate(**e, **kw) for e in seq]

    def measure_reverse(backend, fmt='indexed', full=False):
        opts = dict(reverse=backend, objective='tns', gradient_format=fmt, full=full)
        return measure(lambda: sequence(short, **opts), args.full_repeats if full else args.repeats, len(short))

    out['scalar'] = measure(lambda: sequence(changes), args.repeats, len(changes))
    rows = sequence(changes)
    out['timing'] = [score(r) for r in rows]
    if not args.baseline:
        out['scalar_check'] = check_scores(rows, ref['timing'])
        out['batch'] = measure(lambda: timer.evaluate_batch(changes), args.repeats, len(changes))
        rows = timer.evaluate_batch(changes)
        out['paths'] = dict(Counter(r['batch_path'] for r in rows))
        out['batch_check'] = check_scores(rows, ref['timing'])
        full_rows = []
        out['full_forward'] = measure(lambda: sequence(changes, full=True), args.full_repeats, len(changes), full_rows)
        out['full_check'] = check_scores(full_rows, ref['timing'])
        out['endpoint_errors_ps'] = []
        for row, change in zip(timer.evaluate_batch(changes, diagnostics=True), changes):
            full = timer.evaluate(**change, full=True, diagnostics=True)
            a, b = row['endpoint_slack_ps'], full['endpoint_slack_ps']
            assert a.keys() == b.keys()
            err = max((abs(t-u) for pin in a for t, u in zip(a[pin], b[pin]) if t != u), default=0.)
            assert err < 1.e-7, err
            out['endpoint_errors_ps'].append(err)
        del row, full, a, b
        print(name, 'forward', out['paths'], out['batch']['wall_ms'], flush=True)
    out['auto'] = measure_reverse('auto')
    if args.baseline:
        out['gpu'] = measure_reverse('gpu')
    else:
        out['resident'] = measure_reverse('resident')
        out['device'] = measure_reverse('resident', 'device')
        import torch
        torch.cuda.empty_cache()
        out['full_reverse'] = measure_reverse('auto', full=True)
    out['reverse_errors'] = []
    for i, edit in enumerate(short):
        cache = args.cache/f'{name}-{i}.npz'
        def grad(backend, **opts):
            return timer.evaluate(**edit, objective='tns', reverse=backend, gradient_format='indexed', **opts)
        if args.baseline:
            old = grad('gpu')
            np.savez(cache, **old['gradients'])
            del old
        else:
            resident = grad('resident')
            snap = timer.evaluate(**edit, objective='tns', reverse='resident', gradient_format='device')
            device_rows = {}
            for axis, ids in [('dload', 'net_ids'), ('ddelay', 'edge_ids')]:
                x = snap['gradients'][axis].cpu().numpy()
                device_rows[ids] = keys = np.flatnonzero((x[0] != 0) | (x[1] != 0))
                device_rows['setup_'+axis] = x[0, keys]
                device_rows['hold_'+axis] = x[1, keys]
                del x
            del snap
            full = grad('cpu', full=True)
            assert resident['timing'] == full['timing']
            with np.load(cache) as old:
                errors = dict(baseline=gradient_error(resident['gradients'], old),
                              full=gradient_error(resident['gradients'], full['gradients']),
                              device_full=gradient_error(device_rows, full['gradients']))
            out['reverse_errors'].append(errors)
            out['workspace_bytes'] = resident['resident_workspace_bytes']
            assert resident['downloaded_rf_pins'] == 0
            del resident, full
    print(name, 'reverse', {k: round(v['wall_ms'], 3) for k, v in out.items()
                            if isinstance(v, dict) and 'wall_ms' in v}, flush=True)
    del timer
    gc.collect()
    if not args.baseline and args.relink:
        out['relinked'] = relink(name)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('designs', nargs='+', choices=CELLS)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--cache', type=Path, default=Path('cache/r6/reference'))
    parser.add_argument('--relink', action='store_true')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--full-repeats', type=int, default=2)
    args = parser.parse_args()
    if not args.baseline and not args.reference:
        parser.error('supply --reference with the baseline JSON')
    assert args.baseline != hasattr(NativeSession, 'evaluate_batch'), binary()
    args.cache.mkdir(exist_ok=True, parents=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    results = {}
    for name in args.designs:
        ref = {} if args.baseline else json.loads(args.reference.read_text())[name]
        results[name] = run(name, args, ref)
        args.output.write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
