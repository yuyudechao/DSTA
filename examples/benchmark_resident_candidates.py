"""Time cold TNS, candidate construction, sparse export and GPU consumption."""
import argparse
import gc
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from dsta.native_design import binary
from examples.benchmark_graph_batch import replace
from examples.benchmark_resident_batch import session, trials, gradient_error, check_scores, score


def timed(fn, n=1):
    start = perf_counter()
    result = fn()
    return result, (perf_counter()-start)*1000/n


def sample(fn, repeats, n):
    first, times = None, []
    for i in range(repeats+1):
        rows, elapsed = timed(fn, n)
        if i:
            times.append(elapsed)
        else:
            first = elapsed
        if i < repeats:
            del rows
    return rows, dict(first_ms=first, samples_ms=times, median_ms=median(times))


def record_cold(name, repeats):
    opts = dict(objective='tns', reverse='gpu_incremental', gradient_format='indexed')
    data = []
    for _ in range(repeats):
        timer = session(name)
        _, forward = timed(timer.evaluate)
        initial, wall = timed(lambda: timer.evaluate(**opts))
        row = dict(wall_ms=wall, forward_ms=forward, total_ms=wall+forward, **{k: initial[k]*1000 for k in
                   ('endpoint_seconds', 'backward_seconds', 'reverse_sweep_seconds')})
        row['groups'] = initial['gpu_total_groups']
        row['cached_rows'] = initial['gpu_group_rows']
        data.append(row)
        print(name, 'cold', row, flush=True)
        if len(data) < repeats:
            del timer, initial
            gc.collect()
    return timer, initial, data


def varied(changes, i):
    return [dict(edit, loads={'dsta_branch': .002*(1+(j+i) % 7)})
            if 'insert_buffers' in edit else edit for j, edit in enumerate(changes)]


def resized(changes, i):
    """Change master or buffer position while preserving each target's connectivity."""
    result = []
    for edit in changes:
        edit = dict(edit)
        if "resizes" in edit:
            edit["resizes"] = {k: f"INVx{(2,4,8)[i%3]}_ASAP7_75t_R" for k in edit["resizes"]}
        if "insert_buffers" in edit:
            b = edit["insert_buffers"][0]
            x, y = b["position"]
            edit["insert_buffers"] = [dict(b, position=(x+54*(i%5), y))]
        result.append(edit)
    return result


def save_rows(cache, name, backend, rows):
    for i, row in enumerate(rows):
        np.savez(cache/f'{name}-{backend}-{i}.npz', timing=score(row), **row['gradients'])


def compare(cache, name, rows, mode, nominal=None):
    results = {}
    for ref in ('previous', 'full'):
        errors, scores = [], []
        for i, row in enumerate(rows):
            with np.load(cache/f'{name}-{ref}-{i}.npz') as target:
                scores.append(target['timing'])
                grad = row['gradients']
                if mode == 'delta':
                    grad = replace(nominal, grad)
                errors.append(gradient_error(grad, target))
        results[ref] = dict(**check_scores(rows, scores), errors=errors)
    return results


def consume(timer, edits, previous, base):
    import torch
    if previous:
        rows = timer.evaluate_batch(edits, objective='tns', gradient_format='delta')
        # Transfer exactly the sparse replacement rows to the optimizer.
        grad = [r['gradients'] for r in rows]
        weights = []
        for ids, axis in [('net_ids','dload'), ('edge_ids','ddelay')]:
            lengths = [len(g[ids]) for g in grad]
            keys = torch.as_tensor(np.concatenate([g[ids] for g in grad]), device='cuda')
            owner = torch.as_tensor(np.repeat(np.arange(len(rows)), lengths), device='cuda')
            values = torch.as_tensor(np.column_stack([np.concatenate([g[h+'_'+axis] for g in grad])
                                                     for h in ('setup', 'hold')]), device='cuda')
            old_ids, old_values = base[axis]
            idx = torch.searchsorted(old_ids, keys)
            weights.append((keys, owner, values - torch.where((old_ids[idx] == keys)[:, None], old_values[idx], 0.)))
        output = torch.zeros((len(rows), 2), device='cuda', dtype=torch.float64)
        for keys, owner, values in weights:
            output.index_add_(0, owner, values*((keys % 17)+1)[:, None])
    else:
        batch = timer.evaluate_sparse_batch(edits)
        output = batch.reduce(lambda ids, values, axis: values*((ids % 17)+1)[:, None])
    torch.cuda.synchronize()
    return output


def run(name, args):
    changes = trials(name)
    n = len(changes)
    data = dict(build=binary().name, edits=changes)
    timer, nominal, data['cold'] = record_cold(name, args.cold)
    for fmt in ('indexed', 'delta'):
        def batch():
            return timer.evaluate_batch(changes, objective='tns', gradient_format=fmt)
        rows, data[fmt] = sample(batch, args.repeats, n)
        print(name, fmt, data[fmt], flush=True)
        assert all(r['batch_path']=='fused' for r in rows)
        if args.baseline and fmt == 'indexed':
            save_rows(args.cache, name, 'previous', rows + [nominal])
        if not args.baseline:
            data[fmt]['validation'] = compare(args.cache, name, rows, fmt, nominal['gradients'])
        del rows
    it = iter(range(args.repeats+1))
    rows, data['varied'] = sample(lambda: timer.evaluate_batch(varied(changes, next(it)),
                                  objective='tns', gradient_format='delta'), args.repeats, n)
    print(name, 'varied', data['varied'], flush=True)
    if args.baseline:
        save_rows(args.cache, name, 'vary', rows)
    else:
        # Replacement row sets can differ by a rounding bit in a shared
        # group. Apply each delta to its own baseline before comparing.
        with np.load(args.cache/f'{name}-previous-{n}.npz') as saved:
            base = dict(saved)
        data['varied']['errors'] = []
        for i, row in enumerate(rows):
            with np.load(args.cache/f'{name}-vary-{i}.npz') as target:
                np.testing.assert_array_equal(score(row), target['timing'])
                a = replace(nominal['gradients'], row['gradients'])
                data['varied']['errors'].append(gradient_error(a, replace(base, target)))
    del rows
    it = iter(range(args.repeats+1))
    rows, data['resized'] = sample(lambda: timer.evaluate_batch(resized(changes, next(it)),
                                  objective='tns', gradient_format='delta'), args.repeats, n)
    print(name, 'resized', data['resized'], flush=True)
    if args.baseline:
        save_rows(args.cache, name, 'resized', rows)
    else:
        data['resized']['errors'] = []
        data['resized']['resident_hits'] = sum(r['candidate_cache_hit'] for r in rows)
        for i, row in enumerate(rows):
            with np.load(args.cache/f'{name}-resized-{i}.npz') as target:
                np.testing.assert_array_equal(score(row), target['timing'])
                a = replace(nominal['gradients'], row['gradients'])
                data['resized']['errors'].append(gradient_error(a, replace(base, target)))
    del rows
    import torch
    torch.cuda.init()
    if not args.baseline:
        batch, data['device_delta'] = sample(lambda: timer.evaluate_sparse_batch(changes), args.repeats, n)
        print(name, 'device_delta', data['device_delta'], flush=True)
        data['device_delta']['validation'] = compare(args.cache, name, batch.to_host(), 'delta', nominal['gradients'])
        data['device_delta']['rows'] = batch.nnz
        data['device_delta']['resident_hits'] = sum(r['candidate_cache_hit'] for r in batch.rows)
        del batch
    base = {}
    for ids, axis in [('net_ids','dload'), ('edge_ids','ddelay')]:
        g = nominal['gradients']
        keys = np.append(g[ids], np.int32(2147483647))
        values = np.column_stack([np.append(g[h+'_'+axis], 0.) for h in ('setup','hold')])
        base[axis] = (torch.as_tensor(keys, device='cuda'), torch.as_tensor(values, device='cuda'))
    consume(timer, changes, args.baseline, base)
    result, data['consume'] = sample(lambda: consume(timer, changes, args.baseline, base), args.repeats, n)
    print(name, 'consume', data['consume'], flush=True)
    if args.baseline:
        np.save(args.cache/f'{name}-consume.npy', result.cpu().numpy())
    else:
        diff = result.cpu().numpy()-np.load(args.cache/f'{name}-consume.npy')
        data['consume']['max_abs'] = float(np.max(abs(diff)))
        assert data['consume']['max_abs'] < 1.e-6
    del result, timer, nominal, base
    gc.collect()
    torch.cuda.empty_cache()
    if args.baseline and not args.reuse_full:
        timer = session(name)
        opts = dict(objective='tns', gradient_format='indexed', full=True, reverse='cpu')
        nominal = timer.evaluate(**opts)
        rows, wall = timed(lambda: [timer.evaluate(**e, **opts) for e in changes], n)
        print(name, 'full', wall, flush=True)
        save_rows(args.cache, name, 'full', rows + [nominal])
        data['full'] = dict(wall_ms=wall, validation=compare(args.cache, name, rows+[nominal], 'indexed'))
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('designs', nargs='+')
    parser.add_argument('--cache', type=Path, default=Path('cache/r9/reference'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cold', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--reuse-full', action='store_true', help='Keep existing full CPU reference files')
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.cache.mkdir(exist_ok=True, parents=True)
    data = {}
    for name in args.designs:
        data[name] = run(name, args)
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
