"""Compare absolute candidate gradients against the preserved build and full CPU pullbacks."""
import argparse
import gc
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from dsta.native_design import binary
from examples.benchmark_resident_batch import trials, session, gradient_error, score, check_scores


def check_batches(name='aes', rounds=16, seed=27):
    """Stress graph reuse with reordered edits, changing grids and independent delta bases."""
    timer, ref = session(name), session(name)
    rng = np.random.default_rng(seed)
    candidates = trials(name)
    opts = dict(objective='tns', gradient_format='indexed')
    nominal = timer.evaluate(**opts, reverse='gpu_incremental')
    result = []
    for i in range(rounds):
        chunk = (1, 2, 4, 8, 16)[i % 5]
        edits = []
        for j in rng.permutation(len(candidates)):
            edit = dict(candidates[j])
            if 'insert_buffers' in edit:
                edit['loads'] = {'dsta_branch': float(rng.uniform(.001, .2))}
            edits.append(edit)
        rows = timer.evaluate_batch(edits, objective='tns', gradient_format='delta',
                                    batch_size=chunk, diagnostics=True)
        errors = []
        scores = []
        for row, edit in zip(rows, edits):
            target = ref.evaluate(**edit, **opts, reverse='cpu', full=True, diagnostics=True)
            assert row['endpoint_slack_ps'] == target['endpoint_slack_ps']
            assert row['gradient_base'] == 'nominal'
            actual = replace(nominal['gradients'], row['gradients'])
            errors.append(gradient_error(actual, target['gradients']))
            scores.append(score(target))
        result.append(dict(chunk=chunk, captures=sum(r['cuda_graph_captures'] for r in rows),
                           replays=sum(r['cuda_graph_replays'] for r in rows),
                           errors={k: max(r[k] for r in errors) for k in errors[0]},
                           **check_scores(rows, scores)))
        restored = timer.evaluate(**opts, reverse='gpu_incremental')
        assert restored['gpu_updated_groups'] == 0
        for k, v in nominal['gradients'].items():
            np.testing.assert_array_equal(v, restored['gradients'][k])
    return dict(build=binary().name, design=name, seed=seed, candidates=len(candidates), rounds=result)


def measure(fn, count, repeats):
    samples = []
    for i in range(repeats + 1):
        start = perf_counter()
        rows = fn()
        elapsed = 1000*(perf_counter()-start)
        record = dict(wall_ms=elapsed/count,
                      captures=sum(r.get('cuda_graph_captures', 0) for r in rows),
                      replays=sum(r.get('cuda_graph_replays', 0) for r in rows))
        if i:
            samples.append(record)
        else:
            warm = record
        if i < repeats:
            del rows
    return dict(warmup=warm, samples=samples, wall_ms=median(s['wall_ms'] for s in samples)), rows


def compare(rows, name, cache, nominal=None):
    results = {}
    for ref in ('full', 'previous'):
        errors, scores = [], []
        for i, row in enumerate(rows):
            with np.load(cache/f'{name}-{ref}-{i}.npz') as target:
                scores.append(target['timing'])
                grad = row['gradients']
                if nominal is not None:
                    assert row['gradient_base'] == 'nominal'
                    grad = replace(nominal, grad)
                errors.append(gradient_error(grad, target))
        results[ref] = dict(**check_scores(rows, scores), errors=errors)
    return results


def replace(base, delta):
    out = {}
    for axis, key in [('dload', 'net_ids'), ('ddelay', 'edge_ids')]:
        ids = out[key] = np.union1d(base[key], delta[key])
        for side in ('setup', 'hold'):
            k = side+'_'+axis
            out[k] = np.zeros(len(ids))
            for update in (base, delta):
                out[k][np.searchsorted(ids, update[key])] = update[k]
    return out


def isolate(name, graph, repeats=9):
    """Run in a fresh process per mode so array validation cannot affect subsequent allocations."""
    edits = trials(name)
    timer = session(name, cuda_graph=graph)
    timer.evaluate(objective='tns', reverse='gpu_incremental', gradient_format='indexed')
    result = dict(build=binary().name, design=name, graph=graph)
    for fmt in ('indexed', 'delta'):
        result[fmt], rows = measure(lambda: timer.evaluate_batch(
            edits, objective='tns', gradient_format=fmt), len(edits), repeats)
        assert all(r['batch_path'] == 'fused' for r in rows)
        del rows
    return result


def repeat_previous(name, repeats):
    """Recheck scalar time on the saved build if the shared host load changes."""
    edits = trials(name)
    timer = session(name)
    timer.evaluate()
    opts = dict(objective='tns', reverse='gpu_incremental')
    timer.evaluate(**opts, gradient_format='indexed')
    result = dict(build=binary().name)
    for fmt in ('indexed', 'delta'):
        result[fmt], rows = measure(lambda: [timer.evaluate(
            **opts, **edit, gradient_format=fmt) for edit in edits], len(edits), repeats)
        del rows
    return result


def run(name, args):
    edits = trials(name)
    count = len(edits)
    data = dict(edits=edits, build=binary().name)
    options = dict(objective='tns', gradient_format='indexed')
    for mode in (['previous', 'full'] if args.baseline else ['direct', 'graph']):
        timer = session(name, **({} if args.baseline else dict(cuda_graph=mode == 'graph')))
        timer.evaluate()
        opts = dict(**options, reverse='cpu' if mode == 'full' else 'gpu_incremental', full=mode == 'full')
        start = perf_counter()
        initial = timer.evaluate(**opts)
        rec = data[mode] = dict(init_ms=1000*(perf_counter()-start),
                                init_captures=initial.get('cuda_graph_captures', 0))
        print(name, mode, 'init', rec, flush=True)
        def scalar():
            return [timer.evaluate(**e, **opts) for e in edits]
        rec['scalar'], rows = measure(scalar, count, 1 if mode == 'full' else args.repeats)
        print(name, mode, 'scalar', rec['scalar']['wall_ms'], flush=True)
        rows.append(timer.evaluate(**opts))
        if args.baseline:
            for i, r in enumerate(rows):
                np.savez(args.cache/f'{name}-{mode}-{i}.npz', timing=score(r), **r['gradients'])
            if mode == 'full':
                rec['scalar']['validation'] = compare(rows, name, args.cache)
        else:
            rec['scalar']['validation'] = compare(rows, name, args.cache)
        del rows
        if mode != 'full':
            rec['scalar_delta'], rows = measure(lambda: [
                timer.evaluate(**e, objective='tns', reverse='gpu_incremental', gradient_format='delta')
                for e in edits], count, args.repeats)
            del rows
            print(name, mode, 'scalar_delta', rec['scalar_delta']['wall_ms'], flush=True)
        if not args.baseline:
            nominal = timer.evaluate(**opts)
            for fmt in ('indexed', 'delta'):
                rec[fmt], rows = measure(lambda: timer.evaluate_batch(
                    edits, objective='tns', gradient_format=fmt), count, args.repeats)
                print(name, mode, fmt, rec[fmt]['wall_ms'], flush=True)
                assert all(r['batch_path'] == 'fused' for r in rows)
                rec[fmt]['validation'] = compare(rows, name, args.cache,
                                                 nominal['gradients'] if fmt == 'delta' else None)
                rec[fmt]['groups'] = [r['gpu_updated_groups'] for r in rows]
                del rows
            undo = timer.evaluate(**opts)
            assert undo['timing'] == nominal['timing']
            rec['undo'] = gradient_error(undo['gradients'], nominal['gradients'])
        del timer, initial
        gc.collect()
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('designs', nargs='+')
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--repeat-previous', action='store_true')
    parser.add_argument('--cache', type=Path, default=Path('cache/r8/reference'))
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    data = {}
    for name in args.designs:
        data[name] = repeat_previous(name, args.repeats) if args.repeat_previous else run(name, args)
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
