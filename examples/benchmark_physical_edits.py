"""Check actual cell edits against independently linked DEFs, then time edit/undo pairs."""
import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from dsta.native_design import NativeSession
from examples.benchmark_buffer_edits import compare


def verify(timer, design, workdir):
    original = (design/'input.def').read_text()
    size = {'_25505_': 'INVx2_ASAP7_75t_R'}
    move = {'place3932': (39000, 19440)}
    trials = {'resize': dict(resizes=size), 'move': dict(placements=move),
              'mixed': dict(resizes=size, placements=move, loads={'_01254_': .013}),
              'undo': {}}
    rows = {}
    timer.evaluate(objective='tns', diagnostics=True)
    for name, edit in trials.items():
        text = original
        if 'resizes' in edit:
            text = text.replace('- _25505_ INVx1_ASAP7_75t_R', '- _25505_ INVx2_ASAP7_75t_R')
        if 'placements' in edit:
            record = next(line for line in text.splitlines() if '- place3932 ' in line)
            text = text.replace(record, record.replace('( 39636 19440 )', '( 39000 19440 )'))
        if edit and text == original:
            raise ValueError('AES fixture does not match expected cell names or positions')
        path = workdir/(name+'.def')
        path.write_text(text)
        ref = NativeSession(design, def_path=path)
        for objective in ('tns', 'wns'):
            opts = dict(objective=objective, diagnostics=True)
            trial = timer.evaluate(**edit, **opts)
            fresh = ref.evaluate(loads=edit.get('loads'), full=True, **opts)
            for key in ('phase_states', 'endpoint_states', 'timing'):
                if trial[key] != fresh[key]:
                    raise AssertionError((name, objective, key))
            errors = compare(trial, fresh)
            if objective == 'tns':
                rows[name] = dict(scheduled=trial['scheduled_rf_pins'], timing=trial['timing'], error=errors)
        del ref
    return trials, rows


def measure(timer, edit, objective, full, repeats):
    timer.evaluate(objective=objective)
    wall = []
    for i in range(2*(repeats+1)):
        start = perf_counter()
        result = timer.evaluate(objective=objective, full=full, **(edit if i % 2 == 0 else {}))
        elapsed = perf_counter()-start
        if i >= 2:
            wall.append(elapsed)
        del result
    return {'median_ms': 1000*median(wall), 'wall_s': wall}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--repeats', type=int, default=5)
    args = p.parse_args()
    if args.repeats < 1:
        p.error('--repeats must be positive')
    design = Path('benchmarks/aes')
    timer = NativeSession(design)
    with TemporaryDirectory() as tmp:
        edits, rows = verify(timer, design, Path(tmp))
    for name, edit in edits.items():
        if not edit:
            continue
        for objective in (None, 'wns', 'tns'):
            results = rows[name][objective or 'forward'] = {}
            for mode in ('adaptive', 'full'):
                results[mode] = measure(timer, edit, objective, mode == 'full', args.repeats)
            print(name, objective, [round(v['median_ms'], 3) for v in results.values()], flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(rows, indent=2)+'\n')


if __name__ == '__main__':
    main()
