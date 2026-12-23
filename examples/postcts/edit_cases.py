"""Build independent edited DEFs and OpenSTA references for the post-CTS sweep."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import re
import shutil
import traceback

from dsta.endpoint_report import digest
from dsta.native_design import NativeSession
from .measure import oracle

LAYOUTS = Path(__file__).resolve().parents[2]/'docs/experiments/postcts/layouts.csv'
COMPONENT = re.compile(r'^    - (\S+) (\S+) [^;]*?PLACED \( (\d+) (\d+) \) (\S+) ;', re.M)
NET = re.compile(r'^    - (\S+) ([^;]*?)\+ USE (SIGNAL|CLOCK)\b[^;]*;', re.M)
PIN = re.compile(r'\( (\S+) (\S+) \)')
STRENGTH = {'INV': ('1', '2'), 'NAND2': ('1', '2'), 'NOR2': ('1', '2'),
            'NAND3': ('1', '2'), 'AND2': ('2', '4'), 'OR2': ('2', '4'),
            'XOR2': ('1', '2'), 'AND3': ('2', '4'), 'NAND4': ('p75', 'p25')}
KINDS = ('size', 'insert', 'bypass', 'delete')


def layouts(work, names):
    with LAYOUTS.open() as f:
        hashes = {r['design']: r['def_sha256'] for r in csv.DictReader(f)}
    for name in names or hashes:
        yield work/'designs'/name, hashes[name]


def records(text):
    cells = {m[1]: (m[2], int(m[3]), int(m[4]), m[0]) for m in COMPONENT.finditer(text, text.index('COMPONENTS '), text.index('END COMPONENTS'))}
    nets = {m[1]: (m[3], PIN.findall(m[2]), m[0]) for m in NET.finditer(text, text.index('\nNETS '))}
    for kind, found in [('COMPONENTS', cells), ('NETS', nets)]:
        if len(found) != int(re.search(r'^'+kind+r' (\d+) ;', text, re.M)[1]):
            raise ValueError(f'Incomplete {kind} parse')
    return cells, nets


def resized(master):
    family, _, rest = master.partition('x')
    if family in STRENGTH:
        old, _, suffix = rest.partition('_')
        a, b = STRENGTH[family]
        return family+'x'+(b if old == a else a)+'_'+suffix


def choose(design, cells, nets):
    # Select once at TC. Prefer active data paths and nontrivial fanout.
    timer = NativeSession(design, buffer_capacity=1)
    g = timer.evaluate(objective='tns', reverse='resident', full=True)['gradients']
    weights = {name: max(abs(a), abs(b)) for name, a, b in
               zip(g['net_names'], g['setup_dload'], g['hold_dload'])}
    active = {b for a, b in zip(g['src_pin'], g['dst_pin']) if a.rpartition('/')[0] != b.rpartition('/')[0]}
    sizes, splits, buffers, upstream = [], [], [], {}
    for net, (use, pins, _) in nets.items():
        for inst, port in pins:
            if port == 'A' and inst != 'PIN' and cells[inst][0].startswith('BUFx'):
                upstream[inst] = net
    for net, (use, pins, _) in nets.items():
        if len(pins) < 2 or len(pins) > 65 or any(i == 'PIN' for i, _ in pins):
            continue
        drivers = [(i, p) for i, p in pins if p in ('Y', 'QN', 'Q')]
        if len(drivers) != 1:
            continue
        driver, port = drivers[0]
        master, x, y, _ = cells[driver]
        weight = weights.get(net, 0.)
        if driver in upstream and nets[upstream[driver]][0] == use:
            src = upstream[driver]
            leaf = all(not cells[i][0].startswith('BUFx') for i, p in pins if i != driver)
            if use == 'SIGNAL' or leaf:
                buffers.append((use == 'SIGNAL', weight > 0, weight, driver, src, net, use))
        if use != 'SIGNAL' or not weight:
            continue
        if resized(master):
            sizes.append((weight, driver, net, resized(master)))
        # Move the final sink so deletion restores the original receiver order.
        sink, pin = [p for p in pins if p != drivers[0]][-1]
        key = sink+'/'+pin
        _, sx, sy, _ = cells[sink]
        splits.append((key in active, len(pins) > 2, weight, net, key, [(x+sx)//2, (y+sy)//2]))
    def valid(options, make):
        for option in sorted(options, reverse=True):
            try:
                timer.evaluate(**make(option))
                return option
            except RuntimeError as exc:
                if not any(k in str(exc) for k in ('constant net', 'Incompatible combinational', 'non-inverting')):
                    raise
        raise ValueError('No eligible edit in '+design.name)
    def insert(o):
        return dict(insert_buffers=[dict(instance='dsta_buf', master='BUFx2_ASAP7_75t_R',
                                         net=o[3], new_net='dsta_split', sinks=[o[4]], position=o[5])])
    _, inst, size_net, master = valid(sizes, lambda o: dict(resizes={o[1]: o[3]}))
    split = valid(splits, insert)
    _, _, _, buf, source, out, use = valid(buffers, lambda o: dict(delete_buffers=[o[3]]))
    return dict(size=dict(resizes={inst: master}), insert=insert(split),
                bypass=dict(delete_buffers=[buf]), delete=dict(delete_buffers=['dsta_buf']),
                size_net=size_net, old_master=cells[inst][0], source=source, out=out, use=use)


def rewrite(text, cells, nets, plan, kind):
    """Edit DEF records directly, independently of the native graph overlay."""
    def count(section, delta):
        nonlocal text
        pattern = r'^'+section+r' (\d+) ;'
        text, n = re.subn(pattern, lambda m: f'{section} {int(m[1])+delta} ;', text, flags=re.M)
        if n != 1:
            raise ValueError(section)

    if kind == 'size':
        (inst, master), = plan[kind]['resizes'].items()
        old = cells[inst][3]
        return text.replace(old, old.replace(cells[inst][0], master, 1), 1)
    if kind == 'insert':
        b, = plan[kind]['insert_buffers']
        x, y = b['position']
        cell = f"    - {b['instance']} {b['master']} + PLACED ( {x} {y} ) N ;\n"
        old = nets[b['net']][2]
        sink = '( '+' '.join(b['sinks'][0].rsplit('/', 1))+' )'
        if old.count(sink) != 1:
            raise ValueError(sink)
        branch = f"    - {b['new_net']} ( {b['instance']} Y ) {sink} + USE SIGNAL ;\n"
        text = text.replace(old, old.replace(sink, f"( {b['instance']} A )"), 1)
        for section, record in [('COMPONENTS', cell), ('NETS', branch)]:
            text = text.replace('\nEND '+section, '\n'+record+'END '+section, 1)
            count(section, 1)
    elif kind == 'bypass':
        buf, = plan[kind]['delete_buffers']
        old, after = nets[plan['source']][2], nets[plan['out']][2]
        loads = ' '.join(f'( {i} {p} )' for i, p in nets[plan['out']][1] if i != buf)
        new = old.replace(f'( {buf} A )', '').replace('+ USE', loads+' + USE')
        text = text.replace(old, new, 1).replace(after, '', 1).replace(cells[buf][3], '', 1)
        count('COMPONENTS', -1)
        count('NETS', -1)
    else:
        raise ValueError(kind)
    return text


def prepare(design, fingerprint, saved=None):
    source = design/'input.def'
    if digest(source) != fingerprint:
        raise ValueError(f'{design.name} differs from layouts.csv')
    text = source.read_text()
    cells, nets = records(text)
    plan = choose(design, cells, nets) if saved is None else saved[design.name]
    hashes = dict(base=fingerprint)
    for kind in ('size', 'insert', 'bypass'):
        dest = design/kind
        dest.mkdir(exist_ok=True)
        for name in ('benchmark.json', 'mcmm.tcl'):
            shutil.copyfile(design/name, dest/name)
        shutil.copytree(design/'sdc', dest/'sdc', dirs_exist_ok=True)
        (dest/'input.def').write_text(rewrite(text, cells, nets, plan, kind))
        hashes[kind] = digest(dest/'input.def')
    if saved is not None and hashes != plan['hashes']:
        raise ValueError(f'{design.name} differs from the saved edit DEFs')
    plan['hashes'] = hashes
    (design/'edits.json').write_text(json.dumps(plan, indent=2)+'\n')
    print(design.name, plan['size'], plan['insert']['insert_buffers'][0]['net'], plan['use'], flush=True)


def reference(design, scene):
    folder = design/scene
    if (folder/'ref.json').is_file() and (folder/'ref.tsv').is_file():
        with (folder/'ref.tsv').open() as f:
            expected = ['#dsta-reference-v1', scene, 'baseline', digest(design/'input.def'),
                        digest(design/'sdc'/f'{scene}.sdc')]
            if f.readline().strip().split('\t') == expected:
                return
    oracle(design, scene, folder)
    print(design.parent.name, design.name, scene, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('names', nargs='*')
    p.add_argument('--stage', choices=['plan', 'oracle', 'both'], default='both')
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--plans', type=Path, help='Replay saved edits.json and verify all target DEF hashes')
    args = p.parse_args()
    saved = json.loads(args.plans.read_text()) if args.plans else None
    jobs = []
    failures = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for design, fingerprint in layouts(args.work.resolve(), args.names):
            if args.stage != 'oracle':
                try:
                    prepare(design, fingerprint, saved)
                except Exception:
                    traceback.print_exc()
                    failures.append(design.name)
                    continue
            if args.stage != 'plan':
                for d in (design, design/'size', design/'insert', design/'bypass'):
                    for scene in ('TC', 'BC', 'WC'):
                        jobs.append(pool.submit(reference, d, scene))
        for job in jobs:
            job.result()
    if failures:
        raise SystemExit('Failed: '+' '.join(failures))


if __name__ == '__main__':
    main()
