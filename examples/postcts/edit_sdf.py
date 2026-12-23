"""Independent TC finite differences using paired OpenSTA SDF increments."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from dsta.endpoint_report import read_slacks
from dsta.native_design import NativeSession
from .edit_cases import KINDS, layouts, records
from .edit_sweep import SIDES
from .measure import ORACLE

SAMPLE = ['s27', 's641', 's1488', 'gcd', 'sha', 'mkPktMerge']


def select_path(design, kind):
    plan = json.loads((design/'edits.json').read_text())
    start = design/'insert' if kind == 'delete' else design
    target = design if kind == 'delete' else design/kind
    cells, _ = records((target/'input.def').read_text())
    session = NativeSession(start, buffer_capacity=1, allow_wide_cones=True)
    opts = dict(objective='tns', reverse='gpu_incremental')
    session.evaluate(**opts, gradient_format='indexed')
    trial = session.evaluate(**opts, **plan[kind])
    if trial['tns_cache_initialized']:
        raise ValueError('Expected an incremental pullback')
    g = trial['gradients']
    # SDF IOPATH applies to both output transitions and every parallel
    # timing arc of this cell pin pair. Compare their joint derivative.
    paths = {}
    for i, (src, dst) in enumerate(zip(g['src_pin'], g['dst_pin'])):
        inst, _, port = src.rpartition('/')
        cell, _, out = dst.rpartition('/')
        if not inst or inst != cell or out != 'Y' or not re.fullmatch(r'\w+', inst):
            continue
        pair = paths.setdefault((inst, port, out), [0., 0.])
        for h, side in enumerate(SIDES):
            pair[h] += g[side+'_ddelay'][i]
    focus = {'size': next(iter(plan['size']['resizes'])), 'insert': 'dsta_buf'}.get(kind)
    def rank(key):
        i, _, _ = key
        return (i == focus, not i.startswith('clk'), max(map(abs, paths[key])), key)
    inst, port, out = key = max((k for k, v in paths.items() if any(v)), key=rank)
    return target, dict(design=design.name, edit=kind, inst=inst, master=cells[inst][0],
                        src=port, dst=out, gradient=paths[key])


def run_sta(target, path, delta):
    env = {k: v for k, v in os.environ.items() if not k.startswith('DSTA_')}
    with TemporaryDirectory(dir=target) as tmp:
        sdf, report = Path(tmp)/'test.sdf', Path(tmp)/'endpoints.tsv'
        inc = f'({delta}:{delta}:{delta})'
        sdf.write_text(f'(DELAYFILE (SDFVERSION "3.0") (TIMESCALE 1ps) '
                       f'(CELL (CELLTYPE "{path["master"]}") (INSTANCE {path["inst"]}) '
                       f'(DELAY (INCREMENT (IOPATH {path["src"]} {path["dst"]} {inc} {inc})))))\n')
        env.update(DSTA_DESIGN=str(target), DSTA_SCENE='TC', DSTA_REFERENCE_SDF=str(sdf),
                   DSTA_ENDPOINT_REF=str(report))
        raw = subprocess.check_output(['openroad', '-no_init', '-threads', '4', '-exit', ORACLE],
                                      text=True, env=env)
        if re.search(r'\[WARNING.*(?:IOPATH|SDF|timing arc)', raw, re.I):
            raise ValueError([s for s in raw.splitlines() if 'WARNING' in s][-5:])
        with report.open() as stream:
            meta = stream.readline().strip().split('\t')
        if meta[2] != 'baseline/DSTA_REFERENCE_SDF='+str(sdf):
            raise ValueError('Missing SDF annotation')
        pins = read_slacks(report, meta)
        values = []
        for side in SIDES:
            minima = {}
            for (pin, _), slack in pins[side].items():
                minima[pin] = min(minima.get(pin, 0.), slack)
            values.append(math.fsum(minima.values()))
        return values


def check(target, path, step):
    plus, minus = (run_sta(target, path, v) for v in (step, -step))
    path.update(step=step, plus=plus, minus=minus,
                central=[(p-m)/(2*step) for p, m in zip(plus, minus)])
    print(path['design'], path['edit'], path['inst'], path['gradient'], path['central'], flush=True)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('names', nargs='*')
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--step', type=float, default=.05)
    args = p.parse_args()
    if not math.isfinite(args.step) or args.step <= 0:
        p.error('step must be positive and finite')
    jobs = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for design, _ in layouts(args.work.resolve(), args.names or SAMPLE):
            for kind in KINDS:
                target, path = select_path(design, kind)
                jobs.append(pool.submit(check, target, path, args.step))
    rows = [f.result() for f in jobs]
    (args.work/'iopath.json').write_text(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
