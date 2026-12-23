"""Time the same nonzero physical perturbations across native engine versions.

Invoke as a script with PYTHONPATH pointing to the engine under test. The
wire arcs below precede cell arcs and are stable for the bundled TC DEFs.
"""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from dsta.native_design import NativeSession


PROBES = {
    'aes': ('_01254_', 219),
    'jpeg': ('_013167_', 44113),
    'nyuzi': ('_102088_', 144569),
}


def measure(name, repeats):
    net, arc = PROBES[name]
    session = NativeSession('benchmarks/'+name)
    session.evaluate(objective='tns')
    rows = {}
    for axis, objective in [('load', None), ('delay', None), ('delay', 'wns'),
                            ('load', 'wns'), ('load', 'tns')]:
        wall, reverse = [], []
        session.evaluate(objective=objective)
        for i in range(repeats+2):
            step = .0002*(1+i%2)
            edits = dict(loads={net: step}) if axis == 'load' else dict(edge_delays={arc: step})
            start = perf_counter()
            result = session.evaluate(objective=objective, **edits)
            elapsed = perf_counter()-start
            if i >= 2:
                wall.append(elapsed)
                reverse.append(result.get('backward_seconds', 0.))
            scheduled = result['scheduled_rf_pins']
            del result
        label = axis+'-'+(objective or 'forward')
        rows[label] = dict(wall=wall, reverse=reverse, rf_pins=scheduled)
        print(name, label, round(1000*median(wall), 3), 'ms', flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--designs', nargs='+', choices=PROBES, default=list(PROBES))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    for name in args.designs:
        data[name] = measure(name, args.repeats)
        args.output.write_text(json.dumps(data, indent=2)+'\n')


if __name__ == '__main__':
    main()
