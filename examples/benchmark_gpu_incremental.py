"""Compare a preserved CPU/GPU build and full CPU against device group updates."""
import argparse
import gc
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from dsta.native_design import binary
from examples.benchmark_resident_batch import CELLS, gradient_error, score, session, shortlist, trials


def evaluate(timer, edit, backend, fmt='indexed'):
    start = perf_counter()
    result = timer.evaluate(**edit, objective='tns', gradient_format=fmt,
                            reverse='cpu' if backend == 'full' else backend,
                            full=backend == 'full')
    row = dict(wall_ms=1e3*(perf_counter()-start), backward_ms=1e3*result['backward_seconds'],
               sweep_ms=1e3*result['reverse_sweep_seconds'],
               endpoint_pins=result['reverse_endpoint_pins'])
    for name in ('gpu_updated_groups', 'gpu_total_groups', 'gpu_group_rows', 'gpu_group_payload_bytes',
                 'gpu_path_terms', 'gpu_local_partials', 'downloaded_gradient_rows', 'downloaded_rf_pins'):
        if name in result:
            row[name] = result[name]
    return result, row


def cycle(timer, edits, backend, fmt, n):
    rows = []
    for i in range(n+1):
        samples = []
        for edit in edits:
            result, stats = evaluate(timer, edit, backend, fmt)
            samples.append(stats)
            del result
        if i:
            rows.append(samples)
    # One sample per round is the mean cost of the four different edits.
    return dict(median={k: median(sum(r[k] for r in group)/len(group) for group in rows)
                        for k in rows[0][0] if k.endswith('_ms')}, samples=rows)


def rebuild(state, row):
    if row['gradient_reset']:
        state.clear()
    grad = row['gradients']
    for axis, ids in [('dload', 'net_ids'), ('ddelay', 'edge_ids')]:
        keys = grad[ids]
        capacity = max(int(keys.max(initial=-1))+1, row['nets'] if axis == 'dload' else row['rf_arc_id_limit'])
        if axis not in state or capacity > state[axis].shape[1]:
            values = np.zeros((2, capacity))
            if axis in state:
                values[:, :state[axis].shape[1]] = state[axis]
            state[axis] = values
        state[axis][0, keys] = grad['setup_'+axis]
        state[axis][1, keys] = grad['hold_'+axis]


def sparse(state):
    result = {}
    for axis, ids in [('dload', 'net_ids'), ('ddelay', 'edge_ids')]:
        values = state[axis]
        keys = np.flatnonzero((values[0] != 0) | (values[1] != 0))
        result[ids] = keys
        result['setup_'+axis] = values[0, keys]
        result['hold_'+axis] = values[1, keys]
    return result


def check_long_sequence(name='aes', steps=1024, interval=32):
    """Accumulate delta replacements without refreshing the GPU group cache."""
    timer, ref = session(name), session(name)
    edits = trials(name)
    state, version, checkpoints = {}, 0, []
    rng = np.random.default_rng(27)
    for i in range(1, steps+1):
        if i % interval == 0:
            edit = {}
        else:
            edit = dict(edits[rng.integers(len(edits))])
            if 'insert_buffers' in edit:
                edit['loads'] = {'dsta_branch': float(rng.uniform(.001, .2))}
        if i % 7 == 0:
            timer.evaluate(**edits[rng.integers(len(edits))])
        row, _ = evaluate(timer, edit, 'gpu_incremental', 'delta')
        assert row['gradient_reset'] == (i == 1)
        assert row['gradient_base_version'] == version
        version = row['gradient_version']
        rebuild(state, row)
        if i % interval in (0, interval-1) or i == steps:
            full, _ = evaluate(ref, edit, 'full')
            assert full['timing'] == row['timing']
            checkpoints.append(dict(step=i, **gradient_error(sparse(state), full['gradients'])))
    return dict(build=binary().name, design=name, steps=steps, checkpoints=checkpoints)


def run(name, args):
    changes = trials(name)
    selected = shortlist(changes)
    sequence = changes + [{}]
    info = dict(build=binary().name, edits=sequence)
    backends = ('cpu', 'resident', 'full') if args.baseline else ('gpu_incremental',)
    for backend in backends:
        # A new session per backend avoids sharing warmed Jacobians and tapes.
        timer = session(name)
        timer.evaluate()
        _, cold = evaluate(timer, {}, backend)
        rec = info[backend] = dict(cold=cold)
        print(name, backend, 'cold', cold, flush=True)
        formats = {'cpu': ['indexed', 'delta'], 'resident': ['indexed', 'device'],
                   'gpu_incremental': ['indexed', 'delta', 'device'], 'full': ['indexed']}
        for fmt in formats[backend]:
            count = args.repeats if backend != 'full' else args.full_repeats
            rec[fmt] = cycle(timer, selected, backend, fmt, count)
            print(name, backend, fmt, rec[fmt]['median'], flush=True)
        # Consecutive absolute edits and undo. Capture baseline arrays outside timing.
        rec['sequence'] = []
        for i, edit in enumerate(sequence):
            row, stats = evaluate(timer, edit, backend)
            data = dict(timing=score(row), stats=stats)
            if args.baseline:
                np.savez(args.cache/f'{name}-{backend}-{i}.npz',
                         timing=score(row), **row['gradients'])
            else:
                assert row['downloaded_rf_pins'] == 0
                data['errors'] = {}
                for ref in ['cpu', 'resident', 'full']:
                    with np.load(args.cache/f'{name}-{ref}-{i}.npz') as expected:
                        np.testing.assert_array_equal(score(row), expected['timing'])
                        data['errors'][ref] = gradient_error(row['gradients'], expected)
            rec['sequence'].append(data)
            del row
        if not args.baseline:
            # Reconstruct deltas without requesting a host tape between edits.
            state, version = {}, 0
            for i, edit in enumerate(sequence):
                r, _ = evaluate(timer, edit, backend, 'delta')
                assert r['gradient_reset'] == (i == 0)
                assert r['gradient_base_version'] == version
                version = r['gradient_version']
                rebuild(state, r)
                with np.load(args.cache/f'{name}-full-{i}.npz') as expected:
                    rec['sequence'][i]['errors']['delta_full'] = gradient_error(sparse(state), expected)
                if i in (0, 5, 11, 13):
                    device, _ = evaluate(timer, edit, backend, 'device')
                    assert device['downloaded_gradient_rows'] == 0
                    values = {k: v.cpu().numpy() for k, v in device['gradients'].items()}
                    with np.load(args.cache/f'{name}-full-{i}.npz') as expected:
                        rec['sequence'][i]['errors']['device_full'] = gradient_error(sparse(values), expected)
                    # Changing the export mode resets the delta chain.
                    snap, _ = evaluate(timer, edit, backend, 'delta')
                    assert snap['gradient_reset']
                    rebuild(state, snap)
                    version = snap['gradient_version']
                    del device, values
        del timer
        gc.collect()
        if 'device' in formats[backend]:
            import torch
            torch.cuda.empty_cache()
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('designs', nargs='+', choices=CELLS)
    p.add_argument('--baseline', action='store_true')
    p.add_argument('--cache', type=Path, default=Path('cache/r7/reference'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--full-repeats', type=int, default=2)
    args = p.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    results = {}
    for name in args.designs:
        results[name] = run(name, args)
        args.output.write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
