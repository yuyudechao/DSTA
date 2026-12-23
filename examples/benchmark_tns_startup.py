"""Time the first TNS query on fresh, identical nominal sessions."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from dsta.native_design import binary
from examples.benchmark_incremental_endpoints import invoke, session


def startup(name, repeats, full, snapshots):
    rows = []
    with np.load(snapshots/(name+'-original.npz')) as source:
        ref = {k: source[k] for k in source.files}
    for _ in range(repeats):
        timer = session(name)
        result, r = invoke(timer, {}, 'indexed', full)
        for key, value in result['gradients'].items():
            np.testing.assert_allclose(value, ref[key], rtol=0., atol=0. if key.endswith('_ids') else 1e-8)
        rows.append([r['wall_ms'], r['reverse_ms']])
        del result, timer
    print(name, 'full' if full else 'incremental', list(map(median, zip(*rows))), flush=True)
    return dict(wall_ms=median(r[0] for r in rows), reverse_ms=median(r[1] for r in rows), samples=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--designs', nargs='+', default=['aes', 'jpeg', 'nyuzi'])
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--full', action='store_true')
    p.add_argument('--snapshots', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.repeats < 1:
        p.error('--repeats must be positive')
    data = dict(native=binary().name, full=args.full)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name in args.designs:
        data[name] = startup(name, args.repeats, args.full, args.snapshots)
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
