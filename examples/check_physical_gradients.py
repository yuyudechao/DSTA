"""Time prepared iterations and validate active RF-delay and driver-load sensitivities."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from dsta.native_design import NativeSession
from examples.profile_designs import DESIGNS


def check(session, objective, nominal, steps):
    rows = []
    grads = nominal['gradients']
    for h in ('setup', 'hold'):
        field = objective + '_ps'
        for var, axis, keyword in [('dload', 'net_names', 'loads'), ('ddelay', 'edge_ids', 'edge_delays')]:
            values = np.asarray(grads[h + '_' + var])
            nz = np.flatnonzero(abs(values) > 1e-7)
            if not len(nz):
                continue
            for i in dict.fromkeys([nz[np.argmax(abs(values[nz]))], nz[len(nz)//2]]):
                param = str(grads[axis][i]) if var == 'dload' else int(grads[axis][i])
                points = {}
                for eps in steps:
                    def value(delta):
                        return session.evaluate(**{keyword: {param:delta}})['timing'][h][field]
                    plus = value(eps)
                    try:
                        minus = value(-eps)
                    except RuntimeError as exc:
                        if 'Negative near-end capacitance' not in str(exc):
                            raise
                        points[str(eps)] = dict(plus=plus, scheme='right', fd=(plus-nominal['timing'][h][field])/eps)
                    else:
                        points[str(eps)] = dict(plus=plus, minus=minus, scheme='central', fd=(plus-minus)/(2*eps))
                row = dict(check=h, parameter=param, type=var, analytic=float(values[i]),
                           nominal=nominal['timing'][h][field], samples=points)
                if var == 'ddelay':
                    row.update(src=str(grads['src_pin'][i]), dst=str(grads['dst_pin'][i]),
                               from_rf=int(grads['src_rf'][i]), to_rf=int(grads['dst_rf'][i]))
                rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--designs', nargs='+', default=DESIGNS)
    parser.add_argument('--objectives', nargs='+', choices=['wns','tns'], default=['wns','tns'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', nargs='+', type=float, default=[0.002, 0.0002])
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    data = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name in args.designs:
        start = perf_counter()
        session = NativeSession(Path('benchmarks') / name)
        item = data[name] = dict(prepare_s=perf_counter()-start)
        for objective in [None, *args.objectives]:
            wall, reverse = [], []
            for _ in range(args.repeats+1):
                start = perf_counter()
                nominal = session.evaluate(objective=objective)
                wall.append(perf_counter()-start)
                if objective:
                    reverse.append(nominal['backward_seconds'])
            record = item[objective or 'forward'] = dict(first_s=wall[0], warm_s=wall[1:],
                                                          timing=nominal['timing'], reverse_s=reverse[1:])
            if objective:
                record['rows'] = check(session, objective, nominal, args.steps)
            args.output.write_text(json.dumps(data,indent=2)+'\n')
            print(name, objective, wall, flush=True)
        del nominal, session

if __name__ == '__main__':
    main()
