"""Check gradients reconstructed from arrivals against edges/ranks saved by CUDA."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from dsta.native_design import NativeSession
from examples.benchmark_iterations import snapshot
from examples.profile_designs import DESIGNS


def compare(design):
    records = {}
    canonical = {}
    for recorded in (False, True):
        session = NativeSession('benchmarks/' + design, record_predecessors=recorded)
        for objective in ('wns', 'tns'):
            row = records.setdefault(objective, {})
            start = perf_counter()
            for attempt in range(2):
                result = session.evaluate(objective=objective)
                if attempt == 0:
                    row['recorded' if recorded else 'reconstructed'] = {
                        'first_s': perf_counter() - start, 'first_backward_s': result['backward_seconds']}
                    start = perf_counter()
            row['recorded' if recorded else 'reconstructed'].update(
                repeat_s=perf_counter() - start, repeat_backward_s=result['backward_seconds'])
            current = snapshot(result['gradients'])
            if recorded:
                timing, reference = canonical.pop(objective)
                assert timing == result['timing']
                errors = {}
                for axis, left in reference.items():
                    right = current[axis]
                    errors[axis] = max((abs(left.get(i, 0.) - right.get(i, 0.))
                                        for i in left.keys() | right.keys()), default=0.)
                row['gradient_linf'] = errors
                if max(errors.values()) > 1e-5:
                    raise AssertionError((design, objective, errors))
            else:
                canonical[objective] = (result['timing'], current)
        del session
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--designs', nargs='+', default=DESIGNS)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = {}
    for design in args.designs:
        rows[design] = compare(design)
        args.output.write_text(json.dumps(rows, indent=2) + '\n')
        print(design, flush=True)


if __name__ == '__main__':
    main()
