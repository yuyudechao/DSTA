"""Compare incremental buffer edits with independently rewritten and relinked DEFs."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from dsta.native_design import NativeSession


# Source net, moved receivers, placement, existing buffer, its input and output nets.
CASES = {
    'aes': ('_01254_', ['_25505_/A', '_25469_/A1'], (28890, 23490),
            'place3932', '_01147_', 'net3932'),
    'jpeg': ('_013167_', ['_107255_/B'], (93150, 41040),
             'place4453', '_035975_', 'net4452'),
    'nyuzi': ('_102088_', ['_423923_/A'], (36504, 319140),
              'place34727', '_245389_', 'net34725'),
    'coralnpu': ('_0144692_', ['_1879988_/A'], (240894, 105300),
                 'place122446', '_0943003_', 'net122429'),
    'aes-clock': ('clknet_2_0_0_clk', ['clkbuf_leaf_1_clk/A'], (13608, 20520),
                  'clkbuf_leaf_0_clk', 'clknet_2_0_0_clk', 'clknet_leaf_0_clk'),
    'aes-leaf-clock': ('clknet_leaf_0_clk', [r'text_out\[5\]$_DFF_P_/CLK'], (12852, 17280),
                       'clkbuf_leaf_1_clk', 'clknet_2_0_0_clk', 'clknet_leaf_1_clk'),
}


def edits(name):
    net, sinks, pos, removed, _, _ = CASES[name]
    buf = dict(instance='dsta_buf', net=net, new_net='dsta_branch', sinks=sinks,
               master='BUFx24_ASAP7_75t_R' if name.endswith('-clock') else 'BUFx2_ASAP7_75t_L',
               position=pos, orientation='FN')
    return {'insert': dict(insert_buffers=[buf]), 'delete': dict(delete_buffers=[removed]),
            'both': dict(insert_buffers=[buf], delete_buffers=[removed])}


def write_trial(text, design, edit, path):
    """Independently edit DEF records. Preserve the receiver order for FLUTE."""
    def record(name):
        row = re.search(r'(?m)^    - '+re.escape(name)+r' [^;]*;', text)
        if not row:
            raise ValueError(name)
        return row[0]

    def adjust(section, delta):
        nonlocal text
        text, count = re.subn(r'(?m)^'+section+r' (\d+) ;',
                               lambda m: f'{section} {int(m[1])+delta} ;', text, count=1)
        assert count == 1

    if 'delete_buffers' in edit:
        _, _, _, buf, source, out = CASES[design]
        before, after = record(source), record(out)
        sinks = after.split(out, 1)[1].split('+ USE')[0].replace(f'( {buf} Y )', '')
        assert f'( {buf} A )' in before and f'( {buf} Y )' in after
        new = before.replace(f'( {buf} A )', '').replace('+ USE', sinks+' + USE')
        text = text.replace(before, new).replace(after, '').replace(record(buf), '')
        adjust('COMPONENTS', -1)
        adjust('NETS', -1)
    for b in edit.get('insert_buffers', []):
        x, y = b['position']
        cell = b['instance']
        row = f"    - {cell} {b['master']} + PLACED ( {x} {y} ) {b['orientation']} ;\n"
        text = text.replace('\nEND COMPONENTS', '\n'+row+'END COMPONENTS')
        old = new = record(b['net'])
        sinks = ['( '+name.replace('/', ' ')+' )' for name in b['sinks']]
        for pin in sorted(sinks, key=old.index):
            new = new.replace(pin, '')
        new = new.replace('+ USE', f'( {cell} A ) + USE')
        branch = ' '.join(sorted(sinks, key=old.index))
        use = 'CLOCK' if '+ USE CLOCK' in old else 'SIGNAL'
        out = f"    - {b['new_net']} ( {cell} Y ) {branch} + USE {use} ;\n"
        text = text.replace(old, new).replace('\nEND NETS', '\n'+out+'END NETS')
        adjust('COMPONENTS', 1)
        adjust('NETS', 1)
    path.write_text(text)


def compare(a, b):
    for key in ('pins', 'nets', 'rf_arcs', 'endpoint_pins'):
        assert a[key] == b[key], (key, a[key], b[key])
    x, y = a['endpoint_slack_ps'], b['endpoint_slack_ps']
    assert x.keys() == y.keys()
    errors = {'endpoint_ps': max((abs(t-u) for pin in x for t, u in zip(x[pin], y[pin])
                                  if t != u), default=0.)}
    for check in ('setup', 'hold'):
        for metric in ('wns_ps', 'tns_ps'):
            errors[check+'_'+metric] = abs(a['timing'][check][metric]-b['timing'][check][metric])
    for axis in ('dload', 'ddelay'):
        def indexed(result):
            g = result['gradients']
            keys = (g['net_names'] if axis == 'dload' else
                    zip(g['src_pin'], g['src_rf'], g['dst_pin'], g['dst_rf'], result['parallel_arc_index']))
            pairs = dict(zip(keys, zip(g['setup_'+axis], g['hold_'+axis])))
            assert len(pairs) == len(g['setup_'+axis])
            return pairs
        left, right = indexed(a), indexed(b)
        for h, check in enumerate(('setup', 'hold')):
            errors[check+'_'+axis] = max((abs(left.get(i, (0., 0.))[h]-right.get(i, (0., 0.))[h])
                                              for i in left.keys() | right.keys()), default=0.)
    if not all(math.isfinite(v) and v < 1e-6 for v in errors.values()):
        raise AssertionError(errors)
    return errors


def measure(steps, objective, repeats, gradient_format='named'):
    # A pair is one actual edit followed by its undo. Report the two separately.
    samples = [[], []]
    for i in range(repeats+1):
        for j, (session, kw) in enumerate(steps):
            start = perf_counter()
            r = session.evaluate(objective=objective, gradient_format=gradient_format, **kw)
            elapsed = perf_counter()-start
            if i:
                samples[j].append([elapsed*1e3, r.get('backward_seconds', 0.)*1e3,
                                   r.get('reverse_sweep_seconds', 0.)*1e3])
            del r
    return {key: dict(zip(('wall_ms', 'backward_ms', 'sweep_ms'), map(median, zip(*values))),
                      samples_ms=values) for key, values in zip(('edit', 'undo'), samples)}


def benchmark(name, repeats, work, modes):
    design = Path('benchmarks')/name.split('-')[0]
    text = (design/'input.def').read_text()
    timer = NativeSession(design)
    opts = dict(objective='tns', diagnostics=True)
    start = perf_counter()
    initial = timer.evaluate(**opts)
    data = dict(first_call_s=perf_counter()-start, initial=initial['timing'])
    # Independent full sweeps on already prepared DEFs avoid charging the
    # reference for disk I/O, parsing, RC extraction, scheduling or relinking.
    original = NativeSession(design, buffer_capacity=0)
    base = original.evaluate(full=True, **opts)
    data['base_error'] = compare(initial, base)
    del initial
    for kind, edit in edits(name).items():
        if kind not in modes:
            continue
        path = work/(name+'-'+kind+'.def')
        write_trial(text, name, edit, path)
        fresh = NativeSession(design, def_path=path, buffer_capacity=0)
        ref = fresh.evaluate(full=True, **opts)
        trial = timer.evaluate(**opts, **edit)
        row = data[kind] = {key: trial[key] for key in (
            'timing', 'sparse_update', 'scheduled_rf_pins', 'reverse_endpoint_pins',
            'reverse_total_pins', 'incremental_reverse')}
        row['error'] = compare(trial, ref)
        indexed = timer.evaluate(objective='tns', gradient_format='indexed', **edit)['gradients']
        for key, values in indexed.items():
            # A broad clock edit can use a full sweep, followed by cache
            # construction on the next call, changing the reduction order.
            np.testing.assert_allclose(values, trial['gradients'][key],
                                       rtol=0., atol=0. if key.endswith('_ids') else 1e-8)
        del indexed
        del trial
        row['undo_error'] = compare(timer.evaluate(**opts), base)
        del ref
        for label, objective, fmt in [('forward', None, 'named'), ('tns', 'tns', 'named'),
                                      ('indexed', 'tns', 'indexed')]:
            entry = row[label] = {}
            entry['incremental'] = measure([(timer, edit), (timer, {})], objective, repeats, fmt)
            entry['full'] = measure([(fresh, dict(full=True)), (original, dict(full=True))],
                                    objective, repeats, fmt)
            print(name, kind, label, {k: round(v['edit']['wall_ms'], 3) for k, v in entry.items()}, flush=True)
        del fresh
    return data


def sequential(name, repeats, work, modes):
    """Fit a large benchmark in one GPU by releasing each graph before relinking."""
    design = Path('benchmarks')/name
    data = {}
    for kind, edit in edits(name).items():
        if kind not in modes:
            continue
        path = work/(name+'-'+kind+'.def')
        write_trial((design/'input.def').read_text(), name, edit, path)
        opts = dict(objective='tns', diagnostics=True)
        timer = NativeSession(design)
        start = perf_counter()
        timer.evaluate(objective='tns', gradient_format='indexed')
        row = data[kind] = dict(first_indexed_s=perf_counter()-start)
        print(name, kind, 'prepared incremental', flush=True)
        trial = timer.evaluate(**opts, **edit)
        for key in ('timing', 'sparse_update', 'scheduled_rf_pins', 'reverse_endpoint_pins',
                    'reverse_total_pins', 'incremental_reverse'):
            row[key] = trial[key]
        timer.evaluate(objective='tns', gradient_format='indexed')
        for label, obj in [('forward', None), ('indexed', 'tns')]:
            row[label] = {'incremental': measure([(timer, edit), (timer, {})], obj, repeats, 'indexed')}
        del timer
        print(name, kind, 'relinking', flush=True)
        fresh = NativeSession(design, def_path=path, buffer_capacity=0)
        row['error'] = compare(trial, fresh.evaluate(full=True, **opts))
        del trial
        for label, obj in [('forward', None), ('indexed', 'tns')]:
            row[label]['full'] = measure([(fresh, dict(full=True))], obj, repeats, 'indexed')
            print(name, kind, label, {k: round(v['edit']['wall_ms'], 3)
                                      for k, v in row[label].items()}, flush=True)
        del fresh
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--designs', choices=CASES, nargs='+', default=['aes', 'jpeg', 'nyuzi', 'aes-clock'])
    p.add_argument('--modes', choices=['insert', 'delete', 'both'], nargs='+',
                   default=['insert', 'delete', 'both'])
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.repeats < 1:
        p.error('repeats must be positive')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    with TemporaryDirectory() as tmp:
        for name in args.designs:
            run = sequential if name == 'coralnpu' else benchmark
            data[name] = run(name, args.repeats, Path(tmp), args.modes)
            args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
