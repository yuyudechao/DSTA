"""Default CUDA inference and reusable technology tables for flat physical designs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sysconfig
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

import numpy as np

from .design_files import files
from .design_inputs import read_lefs, read_rc, read_sdc
from .liberty_prune import compact
from .liberty_syntax import read_liberty

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(__file__).with_name('native_design.cpp')
HEADER = SRC.with_name('native_liberty.hpp')
KERNEL = SRC.with_name('design_forward.cu')


@lru_cache(maxsize=1)
def binary():
    flute = SRC.with_name('flute')
    sources = b''.join((flute/name).read_bytes() for name in ('flute.cpp','flute.h','tables.S','POWV9.dat','POST9.dat'))
    version = sha256(sources + SRC.read_bytes() + SRC.with_name('native_adjoint.hpp').read_bytes() + SRC.with_name('steiner_rc.hpp').read_bytes() + HEADER.read_bytes() + SRC.with_name('liberty_condition.hpp').read_bytes() + KERNEL.read_bytes() + KERNEL.with_name('rc_waveform.hpp').read_bytes() + KERNEL.with_name('native_reverse.hpp').read_bytes()).hexdigest()[:16]
    return ROOT/'cache'/f'_native_design_{version}.so'


def build():
    import subprocess
    import torch

    target = binary()
    kernel = 'design_cuda_' + sha256(KERNEL.read_bytes() + KERNEL.with_name('rc_waveform.hpp').read_bytes() + KERNEL.with_name('native_reverse.hpp').read_bytes()).hexdigest()[:12] + '.so'
    nvcc = shutil.which('nvcc')
    cuda_root = Path(nvcc).resolve().parents[1] if nvcc else Path('/usr/local/cuda')
    with TemporaryDirectory(dir=target.parent) as tmp:
        out = Path(tmp)/target.name
        subprocess.run([
            'c++', '-std=c++17', '-O3', '-DNDEBUG', '-shared', '-fPIC', '-fopenmp',
            '-I' + sysconfig.get_path('include'), '-I' + str(Path(torch.__file__).parent/'include'),
            '-I' + str(cuda_root/'include'), str(SRC), str(SRC.with_name('flute')/'flute.cpp'),
            str(SRC.with_name('flute')/'tables.S'), '-Wa,-I,'+str(SRC.with_name('flute')), '-L' + str(cuda_root/'lib64'),
            '-L' + str(target.parent), '-l:' + kernel, '-lcudart', '-Wl,-rpath,$ORIGIN', '-o', str(out),
        ], check=True)
        out.replace(target)


@lru_cache(maxsize=1)
def extension():
    spec = importlib.util.spec_from_file_location('_native_design', binary())
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    return native


def library(path, geometries, cache):
    cells, shapes, data = extension().liberty(compact(read_liberty(path)), geometries)
    with NamedTemporaryFile(dir=cache.parent, delete=False) as stream:
        metadata = json.dumps(cells, separators=(',', ':')).encode()
        np.savez(stream, meta=np.frombuffer(metadata, np.uint8), shapes=shapes, data=data)
    os.replace(stream.name, cache)


def technology(lefs, libs, folder, workers):
    folder.mkdir(parents=True, exist_ok=True)
    shared = sha256(b'dsta-tech-1')
    readers = [HEADER, SRC.with_name('liberty_prune.cpp'), SRC.with_name('liberty_syntax.py'),
               SRC.with_name('design_inputs.py')]
    for path in [*readers, *lefs]:
        shared.update(sha256(path.read_bytes()).digest())
    packs, missing = [], []
    for path in libs:
        key = shared.copy()
        key.update(path.read_bytes())
        pack = folder/(key.hexdigest() + '.npz')
        packs.append(pack)
        if not pack.is_file():
            missing.append((path, pack))
    if missing:
        geometry = read_lefs(lefs, average_centers=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = [pool.submit(library, path, geometry, pack) for path, pack in missing]
            for task in tasks:
                task.result()
    result = []
    for pack in packs:
        with np.load(pack, allow_pickle=False) as data:
            result.append((json.loads(data['meta'].tobytes()), data['shapes'], data['data']))
    return result, not missing


def inputs(design,scene,workers,cache_dir,no_cache=False):
    net, sdc, rc, lefs, libs, platform = files(design, scene)
    tech_lefs = lefs
    manifest = design/'benchmark.json'
    if manifest.is_file():
        tech_name = json.loads(manifest.read_text()).get('tech_lef')
        if tech_name:
            tech_lefs = [platform/tech_name]
        elif (platform/'lef/asap7_tech_1x_201209.lef').is_file():
            # Earlier bundled manifests inherit their platform technology LEF.
            tech_lefs = [platform/'lef/asap7_tech_1x_201209.lef']
    wire_rc = read_rc(rc, platform, scene, technology_lefs=tech_lefs)
    constraints = read_sdc(sdc, platform)
    cache = TemporaryDirectory() if no_cache else nullcontext(cache_dir/'technology')
    tech_start = perf_counter()
    with cache as folder:
        tech, hit = technology(lefs, libs, Path(folder), workers)
    tech_seconds = perf_counter()-tech_start
    config = asdict(constraints)
    budget_pairs = [('DATA_INPUTS', 'REGISTERS'), ('REGISTERS', 'OUTPUTS'), ('DATA_INPUTS', 'OUTPUTS')]
    config['budgets'] = [constraints.max_delays.get(pair, 0.) for pair in budget_pairs]
    return net,sdc,wire_rc,tech,config,hit,tech_seconds


class NativeSession:
    """Reuse a nominal physical graph. Each call supplies deltas from that graph."""
    def __init__(self,design,scene='TC',workers=4,device=0,cache_dir=None,record_predecessors=False):
        net,_,rc,tech,cfg,_,_=inputs(Path(design),scene,workers,Path(cache_dir or ROOT/'cache/graphs'))
        cfg["record_predecessors"]=record_predecessors
        self.engine=extension().prepare(str(net),tech,cfg,rc,workers,device)

    def evaluate(self, *, loads=None, edge_delays=None, objective=None, candidates=8, diagnostics=False, full=False, reverse='auto'):
        """Return native timing and sparse first-order sensitivities when an objective is given."""
        return self.engine.evaluate(0 if candidates=='all' else candidates,loads or {},edge_delays or {},objective or '',diagnostics,full,reverse)


def try_main(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('design', nargs='?', type=Path)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--scene', default='TC')
    parser.add_argument('--workers', type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument('--candidates', type=lambda v: 0 if v=='all' else int(v), default=8)
    parser.add_argument('--endpoints', type=Path)
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument('--physical-gradients', type=Path, metavar='SPARSE.npz')
    outputs.add_argument('--gradients', type=Path, metavar='DENSE.npz')
    parser.add_argument('--backend',choices=('auto','torch','native'),default='auto')
    parser.add_argument('--objective', choices=('wns','tns'),default='wns')
    parser.add_argument('--load',action='append',nargs=2,default=[])
    parser.add_argument('--native-edge-delay','--edge-delay',dest='native_edge_delay',action='append',nargs=2,default=[])
    parser.add_argument('--output-load', type=float)
    parser.add_argument('--input-slew', type=float)
    parser.add_argument('--clock-electrical',choices=('graph','path'),default='graph')
    parser.add_argument('--slew-scope',choices=('graph','path'),default='graph')
    parser.add_argument('--trace-pins', type=Path)
    parser.add_argument('--electrical', choices=('node','edge'), default='edge')
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--compare', type=Path)
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument('--no-cache', action='store_true')
    cache.add_argument('--cache-dir', type=Path, default=ROOT/'cache'/'graphs')
    options, rest = parser.parse_known_args(argv)
    if rest or options.backend=='torch' or not options.design or options.device == 'cpu' or not binary().exists():
        return False
    if options.candidates < 0 or options.workers < 1:
        return False
    if options.device not in ('auto', 'cuda') and not options.device.startswith('cuda:'):
        return False
    native = extension()
    if not native.devices():
        return False
    start = perf_counter()
    net,sdc,wire_rc,tech,config,hit,tech_seconds = inputs(options.design,options.scene,options.workers,options.cache_dir,options.no_cache)
    gradient_file=options.physical_gradients or options.gradients
    if gradient_file and options.electrical != 'edge':
        parser.error('physical gradients require edge-parallel electrical propagation')
    for key, values, convert in [('load_delta',options.load,str),('arc_delta',options.native_edge_delay,int)]:
        changes = {}
        for name,value in values:
            number=float(value)
            if not np.isfinite(number): parser.error('non-finite electrical perturbation')
            name=convert(name)
            changes[name]=changes.get(name,0.)+number
        config[key]=changes
    if gradient_file:
        config["dense_gradients"]=bool(options.gradients)
        config["objective"]=options.objective
    for opt, key in [(options.output_load,'output_load'),(options.input_slew,'data_slew')]:
        if opt is not None:
            if not np.isfinite(opt) or opt<0: parser.error('invalid electrical boundary')
            config[key]=config[key]+opt if key=="output_load" else opt
    config["share_clock"] = options.clock_electrical=="graph"
    config["graph_slew"] = options.slew_scope=="graph" and options.electrical!="node"
    config["profile"] = options.profile
    if options.trace_pins:
        config["trace_pins"] = set(options.trace_pins.read_text().splitlines())
    config["electrical"] = options.electrical
    scratch = TemporaryDirectory() if options.compare and not options.endpoints else nullcontext(None)
    with scratch as stage:
        path = options.endpoints or (Path(stage)/'endpoints.tsv' if stage else None)
        index = int(options.device.split(':')[1]) if ':' in options.device else 0
        metrics = native.run(str(net), tech, config, wire_rc,
                             options.workers, options.candidates, index, str(path) if path else '')
        if gradient_file:
            with gradient_file.open('wb') as stream:
                np.savez_compressed(stream, model="native_physical_v1", objective=options.objective, **metrics.pop('gradients'))
            metrics['gradient_model']='native_hard_active_path'
        if options.trace_pins:
            for record in metrics['trace']:
                for key, value in record.items():
                    if isinstance(value, float) and not np.isfinite(value):
                        record[key] = None
        if options.compare:
            from .endpoint_report import compare, digest
            meta = ['#dsta-reference-v1', options.scene, 'baseline', digest(net), digest(sdc)]
            metrics['comparison'] = compare(path, options.compare, meta)
    if options.profile:
        metrics['profile']['technology_s'] = tech_seconds
    metrics.update(scene=options.scene, clock_period_ps=config["period"], state='independent', device='cuda',
                   kernel='cuda_fused', electrical_schedule=options.electrical, cache_hit=False,
                   technology_cache_hit=hit, runtime_seconds=perf_counter() - start)
    print(json.dumps(metrics, indent=2, allow_nan=False))
    return True
