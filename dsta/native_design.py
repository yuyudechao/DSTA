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
DEFAULT_CANDIDATES = 16
SRC = Path(__file__).with_name('native_design.cpp')
HEADER = SRC.with_name('native_liberty.hpp')
KERNEL = SRC.with_name('design_forward.cu')


@lru_cache(maxsize=1)
def binary():
    flute = SRC.with_name('flute')
    sources = b''.join((flute/name).read_bytes() for name in ('flute.cpp','flute.h','tables.S','POWV9.dat','POST9.dat'))
    headers = ('native_adjoint.hpp', 'native_resident.hpp', 'native_gpu_groups.hpp', 'native_groups.cuh',
               'native_batch.hpp', 'native_buffers.hpp', 'native_endpoints.hpp', 'steiner_rc.hpp',
               'liberty_condition.hpp', 'rc_waveform.hpp', 'native_reverse.hpp')
    version = sha256(sources + SRC.read_bytes() + HEADER.read_bytes() + KERNEL.read_bytes() +
                     b''.join(SRC.with_name(h).read_bytes() for h in headers)).hexdigest()[:16]
    return ROOT/'cache'/f'_native_design_{version}.so'


def build():
    import subprocess
    import torch

    from .design_cuda import BINARY

    target = binary()
    kernel = BINARY.name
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
    # OpenDB 72927a6802 raised the default minimum routing layer to M2.
    # Standalone manifests retain the original M1 convention.
    min_layer = 1
    if manifest.is_file():
        spec = json.loads(manifest.read_text())
        min_layer = spec.get('min_routing_layer', 2)
        tech_name = spec.get('tech_lef')
        if tech_name:
            tech_lefs = [platform/tech_name]
        elif (platform/'lef/asap7_tech_1x_201209.lef').is_file():
            # Earlier bundled manifests inherit their platform technology LEF.
            tech_lefs = [platform/'lef/asap7_tech_1x_201209.lef']
    wire_rc = read_rc(rc, platform, scene, technology_lefs=tech_lefs, min_routing_layer=min_layer)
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


class SparseBatch:
    """Owning CUDA snapshots of TNS changes for independent trials.

    rows holds the usual timing and group statistics, in input order.
    column('dload') and column('ddelay') each return (trial_ids, ids,
    replacements, differences). IDs are int64. The two FP64 matrices have
    shape (nnz, 2), with setup first and hold second. Order within an axis
    is unspecified. A zero replacement removes an active coordinate.
    """
    def __init__(self, rows, chunks, device):
        import torch
        self.rows = rows
        self._chunks = chunks
        self.device = torch.device('cuda', device)
        self.nnz = sum(keys.shape[1] for keys, _, _ in chunks)

    def column(self, axis):
        """Return the packed CUDA columns for one axis, including all trials."""
        import torch
        if axis not in ('dload', 'ddelay'):
            raise ValueError("axis must be 'dload' or 'ddelay'")
        parts = []
        for keys, values, split in self._chunks:
            section = slice(None, split) if axis == 'dload' else slice(split, None)
            parts.append((keys[1, section], keys[0, section], values[0, section], values[1, section]))
        if not parts:
            ids = torch.empty(0, dtype=torch.int64, device=self.device)
            values = torch.empty((0, 2), dtype=torch.float64, device=self.device)
            return ids, ids, values, values
        if len(parts) == 1:
            return parts[0]
        return tuple(torch.cat(tensors) for tensors in zip(*parts))

    def reduce(self, transform):
        """Sum transform(ids, differences, axis) into a CUDA (trials, 2) tensor.

        The callback returns one FP64 setup/hold pair per input row. With
        a linear weighting, add the nominal score once per trial to obtain
        the full directional derivative. Empty axes are skipped.
        """
        import torch
        out = torch.zeros((len(self.rows), 2), dtype=torch.float64, device=self.device)
        for axis in ('dload', 'ddelay'):
            trials, ids, _, change = self.column(axis)
            if ids.numel():
                out.index_add_(0, trials, transform(ids, change, axis))
        return out

    def to_host(self):
        """Explicitly download sorted replacements in evaluate_batch delta format."""
        rows = [dict(r, gradients={}) for r in self.rows]
        for axis, id_key in [('dload', 'net_ids'), ('ddelay', 'edge_ids')]:
            owner, ids, values, _ = self.column(axis)
            owner, ids, values = owner.cpu().numpy(), ids.cpu().numpy(), values.cpu().numpy()
            order = np.lexsort((ids, owner))
            bounds = np.searchsorted(owner[order], np.arange(len(rows)+1))
            for i, row in enumerate(rows):
                take = order[bounds[i]:bounds[i+1]]
                grad = row['gradients']
                grad[id_key] = ids[take].astype(np.int32)
                grad['setup_'+axis] = values[take, 0]
                grad['hold_'+axis] = values[take, 1]
        return rows


class NativeSession:
    """Prepare the design or a replacement DEF with the same technology and SDC.

    cuda_graph enables CUDA Graph scheduling of incremental TNS pullbacks.
    Reserve buffer_capacity inserted buffers for net edits.
    Use def_path to load that DEF without rewriting the design manifest.
    For scalar validation, allow_wide_cones keeps the incremental schedule
    even when more than a third of the graph is dirty. Initial evaluation
    and explicit full=True still run full sweeps. Batch limits are unchanged.
    """
    def __init__(self, design, scene='TC', workers=4, device=0, cache_dir=None,
                 record_predecessors=False, *, def_path=None, buffer_capacity=64, cuda_graph=True,
                 allow_wide_cones=False):
        net, _, rc, tech, cfg, _, _ = inputs(Path(design), scene, workers, Path(cache_dir or ROOT/'cache/graphs'))
        self.device = device
        cfg["allow_wide_cones"] = allow_wide_cones
        cfg["cuda_graph"] = cuda_graph
        cfg["record_predecessors"] = record_predecessors
        cfg["buffer_capacity"] = buffer_capacity
        self.engine = extension().prepare(str(net if def_path is None else def_path), tech, cfg, rc, workers, device)

    def evaluate(self, *, loads=None, edge_delays=None, objective=None, candidates=DEFAULT_CANDIDATES, diagnostics=False,
                 full=False, reverse='auto', resizes=None, placements=None,
                 insert_buffers=(), delete_buffers=(), gradient_format='named'):
        """Evaluate an absolute trial and optionally return sparse sensitivities.

        resizes maps instance names to compatible combinational Liberty masters.
        placements maps instance names to integer (x, y) in DEF database units,
        preserving orientation. Omitted edits revert to the prepared DEF.
        delete_buffers names original non-inverting buffers to bypass.
        insert_buffers is an ordered list of dicts with instance, master, net,
        new_net, sinks (pin names), position (DBU), and optional orientation.
        Deletions precede insertions. Each insertion may split a previous net.
        reverse='gpu_incremental' caches sparse contributions on the GPU
        in groups of 16 endpoints for objective='tns'. Use gpu_updated_groups,
        gpu_total_groups and tns_cache_initialized to inspect reuse. The first
        request, a full sweep or a launch-width change rebuilds the groups.
        reverse='resident' runs a full GPU pullback for TNS or WNS.
        With either GPU backend, gradient_format='device' returns CUDA
        float64 tensors dload and ddelay of shape (2, id_limit), setup first.
        Removed IDs stay zero. Device snapshots cannot be combined with diagnostics.
        gradient_format='indexed' exports the same nonzero coordinates as
        NumPy arrays keyed by session net_ids and edge_ids, without names.
        For objective='tns', 'delta' gives replacement rows since the previous
        delta export. Clear the consumer state on gradient_reset, otherwise
        match gradient_base_version to the last gradient_version. A zero pair
        removes the row. A non-delta TNS query starts a new chain.
        """
        return self.engine.evaluate(0 if candidates == 'all' else candidates, loads or {}, edge_delays or {},
                                    objective or '', diagnostics, full, reverse, resizes or {}, placements or {},
                                    list(insert_buffers), list(delete_buffers), gradient_format)

    def evaluate_batch(self, trials, *, candidates=DEFAULT_CANDIDATES, batch_size=32, diagnostics=False,
                       objective=None, gradient_format='indexed'):
        """Screen independent absolute edits, in input order, against the original DEF.

        Each mapping accepts the six edit arguments of evaluate(). By default
        only scores are returned. objective='tns' also returns setup/hold
        gradients. 'indexed' and 'device' give independent snapshots. 'delta'
        gives replacement rows relative to the nominal indexed gradient for
        the same K. Zero pairs remove a coordinate. A TNS batch ends any
        scalar delta chain. 'device_delta' returns a SparseBatch instead of a list.
        In mixed TNS batches, reusable fused rows can report candidate_cache_hit
        while clock or wide fallback rows are recomputed individually.
        CUDA Graph counters are per chunk on its first row.
        batch_size limits simultaneous trials. candidates is launch width K.
        A scalar fallback handles clock edits and broad cones. The session
        ends at nominal timing. diagnostics adds all RF endpoint slacks.
        """
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        edits = []
        for trial in trials:
            trial = dict(trial)
            edits.append((trial.pop('loads', {}), trial.pop('edge_delays', {}),
                          trial.pop('resizes', {}), trial.pop('placements', {}),
                          list(trial.pop('insert_buffers', ())), list(trial.pop('delete_buffers', ()))))
            if trial:
                raise ValueError(f'Unsupported batch arguments {list(trial)}')
        chunks = []
        rows = self.engine.evaluate_batch(0 if candidates == 'all' else candidates, edits, batch_size, diagnostics,
                                          objective or '', gradient_format, chunks)
        if gradient_format == 'device_delta':
            return SparseBatch(rows, chunks, self.device)
        return rows

    def evaluate_sparse_batch(self, trials, *, candidates=DEFAULT_CANDIDATES, batch_size=32, diagnostics=False):
        """Evaluate TNS gradients and return a SparseBatch without a host gradient transfer.

        Repeated submissions with the same trial structure reuse resident GPU
        candidate buffers. Nonzero load and delay values can change in place.
        Compatible sizing and geometry changes can reuse the layout after
        RC extraction. Scalar evaluation, changed connectivity or a new K
        invalidate the prepared batch. Each result owns its CUDA storage.
        """
        return self.evaluate_batch(trials, candidates=candidates, batch_size=batch_size,
                                   diagnostics=diagnostics, objective='tns', gradient_format='device_delta')


def try_main(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('design', nargs='?', type=Path)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--scene', default='TC')
    parser.add_argument('--workers', type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument('--candidates', type=lambda v: 0 if v=='all' else int(v), default=DEFAULT_CANDIDATES)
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
