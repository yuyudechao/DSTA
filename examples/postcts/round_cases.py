"""Generate a closed post-CTS edit sequence and independent OpenSTA targets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil

from dsta.endpoint_report import digest
from dsta.native_design import NativeSession
from .edit_cases import LAYOUTS, layouts, records, reference, resized, rewrite

# One toggle per transition, including the wrap back to nominal.
# Bits: first resize, insertion, original buffer bypass, chained insertion, second resize.
STATES = (0, 16, 17, 1, 3, 11, 27, 31, 23, 21, 5, 4, 6, 14, 10, 2)
SCENES = ('TC', 'BC', 'WC')
PLANS = LAYOUTS.parent.parent/'postcts_edits/edits.json'


def edits(plan, mask):
    sizes = {**(plan['size']['resizes'] if mask & 1 else {}),
             **(plan['second'] if mask & 16 else {})}
    inserts = plan['insert']['insert_buffers'] if mask & 2 else []
    if mask & 8:
        inserts = inserts + [plan['chain']]
    return dict(resizes=sizes, insert_buffers=inserts,
                delete_buffers=plan['bypass']['delete_buffers'] if mask & 4 else [])


def expand(design, cells, nets, plan):
    timer = NativeSession(design, buffer_capacity=2)
    first, = plan['size']['resizes']
    for name, (master, *_) in cells.items():
        if name != first and resized(master):
            try:
                timer.evaluate(resizes={name: resized(master)})
            except RuntimeError as e:
                if 'Incompatible combinational' not in str(e):
                    raise
                continue
            plan['second'] = {name: resized(master)}
            break
    if 'second' not in plan:
        raise ValueError('No second gate in '+design.name)
    buf, = plan['insert']['insert_buffers']
    # A bypass may remove either the parent net or the selected sink.
    if buf['net'] in (plan['source'], plan['out']):
        for net, (use, pins, _) in nets.items():
            if use != 'SIGNAL' or net in (plan['source'], plan['out']) or len(pins) != 2:
                continue
            if any(i == 'PIN' for i, p in pins):
                continue
            driver = [i for i, p in pins if p == 'Y']
            if len(driver) != 1:
                continue
            sink, pin = next(p for p in pins if p[1] != 'Y')
            xy = [(a+b)//2 for a, b in zip(cells[driver[0]][1:3], cells[sink][1:3])]
            buf.update(net=net, sinks=[sink+'/'+pin], position=xy)
            try:
                timer.evaluate(**plan['insert'], **plan['bypass'])
            except RuntimeError as e:
                if 'constant net' not in str(e):
                    raise
                continue
            break
        else:
            raise ValueError('No alternate insertion')
    sink = buf['sinks'][0].rsplit('/', 1)[0]
    xy = [(a+b)//2 for a, b in zip(buf['position'], cells[sink][1:3])]
    plan['chain'] = dict(buf, instance='dsta_chain', net=buf['new_net'], new_net='dsta_tail', position=xy)
    timer.evaluate(**edits(plan, 31))
    return plan


def target(design, mask):
    return design/'rounds'/str(mask)


def prepare(design, sha, plans, saved):
    source = design/'input.def'
    if digest(source) != sha:
        raise ValueError('Layout mismatch '+design.name)
    text = source.read_text()
    cells, nets = records(text)
    plan = plans[design.name]
    if not saved:
        plan = expand(design, cells, nets, plan)
    hashes = {}
    # Disjoint original records can be rewritten independently. The second
    # insertion targets the branch created by the first, never the base net.
    split = rewrite(text, cells, nets, plan, 'insert')
    chained = rewrite(split, {}, records(split)[1], {'insert': {'insert_buffers': [plan['chain']]}}, 'insert')
    for mask in STATES:
        data = chained if mask & 8 else split if mask & 2 else text
        if mask & 4:
            data = rewrite(data, cells, nets, plan, 'bypass')
        for inst, master in edits(plan, mask)['resizes'].items():
            data = rewrite(data, cells, nets, {'size': {'resizes': {inst:master}}}, 'size')
        dest = target(design, mask)
        dest.mkdir(parents=True, exist_ok=True)
        for f in ('benchmark.json', 'mcmm.tcl'):
            shutil.copyfile(design/f, dest/f)
        shutil.copytree(design/'sdc', dest/'sdc', dirs_exist_ok=True)
        (dest/'input.def').write_text(data)
        hashes[str(mask)] = digest(dest/'input.def')
    if len(set(hashes.values())) != len(STATES) or (saved and hashes != plan['hashes']):
        raise ValueError('Unexpected target hash '+design.name)
    plan['hashes'] = hashes
    (design/'rounds/plan.json').write_text(json.dumps(plan, indent=2))
    print('planned', design.name, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('names', nargs='*')
    p.add_argument('--jobs', type=int, default=6)
    p.add_argument('--plans', type=Path)
    p.add_argument('--scene', choices=SCENES)
    args = p.parse_args()
    plans = json.loads((args.plans or PLANS).read_text())
    jobs = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for design, sha in layouts(args.work.resolve(), args.names):
            prepare(design, sha, plans, bool(args.plans))
            for scene in ([args.scene] if args.scene else SCENES):
                for mask in STATES:
                    jobs.append(pool.submit(reference, target(design, mask), scene))
        for job in jobs:
            job.result()


if __name__ == '__main__':
    main()
