"""Map external RTL to the repository's ASAP7 library and physically build clock trees."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLATFORM = ROOT / 'platform/asap7'
REVISIONS = {
    'orfs': 'df44b09f7fa26c05714b9670d860253315c9145d',
    'vtr': '7ddb18613e7cbcf29e008e22d762793fb7a294c0',
    'iscas': 'c95f007501cbbd0c62f9280ab9b11cdbe1c21141',
}


def fetch(work):
    """Fetch into new directories only. Existing revisions are checked in cases()."""
    repos = {
        'orfs': ('The-OpenROAD-Project/OpenROAD-flow-scripts',
                 ['flow/designs/src/'+d for d in
                  ('gcd', 'spi', 'uart', 'picorv32', 'riscv32i', 'dynamic_node', 'tpu')]),
        'vtr': ('verilog-to-routing/vtr-verilog-to-routing', ['vtr_flow/benchmarks/verilog']),
        'iscas': ('bluesceada/iscas89_hl_verilog', []),
    }
    for name, (repo, paths) in repos.items():
        target = work/name
        if target.exists():
            continue
        target.mkdir(parents=True)
        def git(*args):
            subprocess.run(['git', *args], cwd=target, check=True)
        git('init', '-q')
        git('remote', 'add', 'origin', f'https://github.com/{repo}.git')
        if paths:
            git('config', 'remote.origin.promisor', 'true')
            git('config', 'remote.origin.partialclonefilter', 'blob:none')
            git('sparse-checkout', 'set', '--cone', *paths)
        filters = ['--filter=blob:none'] if paths else []
        git('fetch', '--depth=1', *filters, 'origin', REVISIONS[name])
        git('checkout', '--detach', 'FETCH_HEAD')


def cases(work):
    for source, revision in REVISIONS.items():
        actual = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=work/source, text=True).strip()
        if actual != revision:
            raise ValueError(f'{source} should be checked out at {revision}')
    for path in sorted((work/'iscas/ISCAS89').glob('*.v')):
        if path.stem == 's953':  # no surviving clock sinks after mapping
            continue
        top = re.search(r'module\s+(\w+)', path.read_text()).group(1)
        yield path.stem, top, 'blif_clk_net', 170, [path]
    src = work/'orfs/flow/designs/src'
    for name, top, period in [
        ('gcd', 'gcd', 250), ('spi', 'spi', 180), ('uart', 'uart', 200),
        ('picorv32', 'picorv32', 480), ('riscv32i', 'riscv', 500),
        ('dynamic_node', 'dynamic_node_top', 320), ('tpu', 'tpu', 400),
    ]:
        yield name, top, 'clk', period, sorted((src/name).glob('*.*v'))
    src = work/'vtr/vtr_flow/benchmarks/verilog'
    for name, top, clock, period in [
        ('sha', 'sha1', 'clk_i', 350), ('diffeq1', 'diffeq_paj_convert', 'clk', 900),
        ('diffeq2', 'diffeq_f_systemC', 'clk', 800), ('mkPktMerge', 'mkPktMerge', 'CLK', 270),
        ('mkSMAdapter4B', 'mkSMAdapter4B', 'wciS0_Clk', 300),
        ('or1200', 'or1200_flat', 'clk', 500), ('spree', 'system', 'clk', 480),
        ('ch_intrinsics_nolatches', 'memset', 'clk', 270),
        ('raygentop_nolatches', 'paj_raygentop_hierarchy_no_mem', 'clk', 500),
        ('blob_merge', 'RLE_BlobMerging', 'clk', 900),
        ('stereovision0', 'sv_chip0_hierarchy_no_mem', 'tm3_clk_v0', 400),
        ('stereovision1', 'sv_chip1_hierarchy_no_mem', 'tm3_clk_v0', 400),
        ('stereovision2', 'sv_chip2_hierarchy_no_mem', 'tm3_clk_v0', 400),
    ]:
        yield name, top, clock, period, [src/(name+'.v')]


def build(work, name, top, clock, period, files):
    dest = work/'designs'/name
    (dest/'sdc').mkdir(parents=True, exist_ok=True)
    libs = sorted((PLATFORM/'lib/NLDM').glob('*_RVT_TT_*.lib*'))
    seq = next(f for f in libs if '_SEQ_' in f.name)
    for i, path in enumerate(files):
        shutil.copyfile(path, dest/f'rtl{i}.v')
    inputs = ' '.join(f'rtl{i}.v' for i in range(len(files)))
    # Even unused RAM modules change Yosys's internal numbering. Match
    # the original source lists used for the published post-CTS layouts.
    no_ram = {'sha', 'diffeq1', 'blob_merge', 'stereovision0', 'stereovision1', 'stereovision2'}
    if files[0].is_relative_to(work/'vtr') and name not in no_ram:
        # VTR distributes these synthesizable RAM definitions separately.
        primitives = (work/'vtr/vtr_flow/primitives.v').read_text()
        ram = re.findall(r'^module (?:single|dual)_port_ram\b.*?^endmodule', primitives, re.M | re.S)
        if len(ram) != 2:
            raise ValueError('Unexpected VTR RAM definitions')
        (dest/'rtl_ram.v').write_text('\n'.join(ram))
        inputs += ' rtl_ram.v'
    (dest/'map.ys').write_text(f"""read_verilog -sv {inputs}
synth -flatten -top {top} -noabc
dfflibmap -liberty {seq}
abc {' '.join('-liberty '+str(f) for f in libs)}
clean
setundef -zero
hilomap -hicell TIEHIx1_ASAP7_75t_R H -locell TIELOx1_ASAP7_75t_R L
splitnets
write_verilog -noattr -noexpr -nohex -nodec mapped.v
""")
    for scene, scale in [('TC', 1), ('BC', .8), ('WC', 1.4)]:
        p = round(period*scale)
        (dest/f'sdc/{scene}.sdc').write_text(f"""create_clock -name core -period {p} [get_ports {clock}]
create_clock -name io -period {p}
set_clock_latency 50 [get_clocks io]
set_input_delay {p/5} -clock io [all_inputs -no_clocks]
set_output_delay {p/5} -clock io [all_outputs]
set_clock_uncertainty -setup 5 [all_clocks]
set_clock_uncertainty -hold 55 [all_clocks]
""")
    shutil.copyfile(ROOT/'benchmarks/aes/mcmm.tcl', dest/'mcmm.tcl')
    manifest = dict(platform=str(PLATFORM), input_def='input.def', corners=['TC','BC','WC'],
                    top=top, clock=clock, period=period, source=str(files[0].relative_to(work).parts[0]))
    with (dest/'build.log').open('w') as log:
        for command in (['yosys', '-s', 'map.ys'], ['openroad', '-no_init', '-threads', '2', '-exit', HERE/'place.tcl']):
            subprocess.run(command, cwd=dest, env=dict(os.environ, TOP=top, PLATFORM_DIR=str(PLATFORM)),
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
    log = (dest/'build.log').read_text()
    for key, label in [('buffers','Buffers Inserted'), ('sinks','Sinks'), ('roots','Clock Roots')]:
        manifest[key] = int(re.findall(r'Total number of '+label+r': (\d+)', log)[-1])
    if not manifest['buffers'] or not manifest['sinks'] or manifest['roots'] != 1:
        raise ValueError('Expected a nonempty single clock tree')
    (dest/'benchmark.json').write_text(json.dumps(manifest))
    for f in [dest/'mapped.v', *dest.glob('rtl*.v')]:
        f.unlink()
    if name == 'spree':
        # Derive a second layout without resynthesizing the clock tree.
        variant = dest.with_name('spree-buffered')
        variant.mkdir(exist_ok=True)
        for f in ['mcmm.tcl', 'benchmark.json']:
            shutil.copyfile(dest/f, variant/f)
        shutil.copytree(dest/'sdc', variant/'sdc', dirs_exist_ok=True)
        with (variant/'build.log').open('w') as log:
            subprocess.run(['openroad', '-no_init', '-threads', '2', '-exit', HERE/'buffer.tcl'],
                           cwd=variant, env=dict(os.environ, PLATFORM_DIR=str(PLATFORM)),
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
    return manifest['buffers'], manifest['sinks']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('names', nargs='*')
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--fetch', action='store_true', help='Fetch missing RTL checkouts at pinned revisions')
    args = parser.parse_args()
    work = args.work.resolve()
    if args.fetch:
        fetch(work)
    def run(case):
        try:
            print(case[0], build(work, *case), flush=True)
            return True
        except Exception as exc:
            print(case[0], str(exc), flush=True)
            return False
    selected = [case for case in cases(work) if not args.names or case[0] in args.names]
    unknown = set(args.names) - {case[0] for case in selected}
    if unknown:
        parser.error('Unknown design(s): '+', '.join(sorted(unknown)))
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(run, selected))
    if not all(results):
        raise SystemExit('See designs/<name>/build.log for failed cases')


if __name__ == '__main__':
    main()
