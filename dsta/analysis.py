"""Assemble one timing scene from an OpenROAD snapshot and same-corner Liberty files."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from .forward_sta import load_tables
from .graph_boundary import extend_graph
from .graph_replay import Replay
from .graph_sta import TableBank, TimingDAG, endpoint_data, scene_arrays, table_rows
from .nonlinear import NonlinearReplay
from .tagged_paths import TaggedPaths


def timing_metrics(endpoints, slacks):
    """Count each physical pin once, using its worse observed transition."""
    pins, inverse = np.unique(endpoints // 2, return_inverse=True)
    worst = np.zeros(len(pins))
    np.minimum.at(worst, inverse, slacks)
    return dict(wns_ps=float(worst.min(initial=0.)), tns_ps=float(worst.sum()))


class TimingScene:
    def __init__(self, folder, scene, liberty):
        self.folder = Path(folder)
        self.scene = scene
        nodes = list(table_rows(self.folder / 'nodes.tsv'))
        levels = np.repeat([int(row[0]) for row in nodes], 2)
        masters = [row[2] for row in nodes]
        pins = [row[3] for row in nodes]
        src, dst, cell, delay, conditions, loads = scene_arrays(self.folder, scene)
        self.loads = loads
        self.edge_count = len(src)
        if loads.shape != (len(nodes), 6):
            raise ValueError('Expected six load/slew values for each nodes.tsv row')
        if any(np.any((v < 0) | (v >= len(levels))) for v in (src, dst)):
            raise ValueError('Edge refers to an unknown RF vertex')
        self.ends = list(table_rows(self.folder / (scene + '.ends')))
        for mode, pin, rf, _, root, rr, _, _ in self.ends:
            if mode not in ('min', 'max') or rf not in ('0', '1') or rr not in ('0', '1'):
                raise ValueError('Invalid endpoint mode or transition')
            if any(not 0 <= int(i) < len(nodes) for i in (root, pin)):
                raise ValueError('Endpoint or launch pin outside nodes.tsv')

        combinational = {}
        sequential = defaultdict(dict)
        for (master, a, b, role, cond), group in load_tables(liberty).items():
            if role == 'combinational':
                for sense in ('rise', 'fall'):
                    if 'cell_' + sense in group and sense + '_transition' in group:
                        combinational[master, a, b, sense, cond] = (
                            group['cell_' + sense], group[sense + '_transition'])
            else:
                sequential[master, a, b, role][cond] = group

        self.descriptors = [[], []]
        self.boundary_grad = None
        self.boundary_counts = {}
        original_ends = self.ends
        path = self.folder / (scene + '.boundaries')
        if path.is_file():
            a, b, levels, self.boundary_grad, self.ends, self.boundary_counts = extend_graph(
                table_rows(path), self.ends, levels, masters, pins, loads, sequential, self.descriptors)
            src, dst = np.r_[src, a], np.r_[dst, b]
            cell = np.r_[cell, np.zeros(len(a), bool)]
            delay = [np.r_[d, np.zeros(len(a))] for d in delay]
        self.endpoint_physical = {2*int(mapped[1])+int(mapped[2]): 2*int(row[1])+int(row[2])
                                  for row, mapped in zip(original_ends, self.ends)}
        self.dag = TimingDAG(levels, src, dst)
        self.cell, self.delay = cell, delay

        edges, ids, keys = [], [], {}
        for i in np.flatnonzero(cell):
            a, b = src[i] // 2, dst[i] // 2
            key = masters[b], pins[a], pins[b], ('rise', 'fall')[dst[i] % 2], conditions[i]
            if key in combinational:
                edges.append(i)
                ids.append(keys.setdefault(key, len(keys)))
        self.edges = np.array(edges, np.int32)
        self.ids = np.array(ids, np.int32)
        self.tables = [[combinational[k][i] for k in keys] for i in (0, 1)]

    def _snapshot_period(self):
        path = self.folder / (self.scene + '.clocks')
        periods = set()
        if path.is_file():
            for _, value in table_rows(path):
                period = float(value)
                if not np.isfinite(period) or period <= 0:
                    raise ValueError(f'Invalid clock period in {path}: {value}')
                periods.add(period)
        if not periods:
            raise ValueError(f'No clock period recorded for {self.scene}. For gradients, re-export the snapshot or pass --period-ps.')
        if len(periods) > 1:
            choices = ', '.join(f'{p:g}' for p in sorted(periods))
            raise ValueError(f'{self.scene} has multiple periods ({choices} ps). Select a reference for gradients with --period-ps.')
        return periods.pop()

    def partials(self, mode, device):
        import torch

        dag, ix = self.dag, self.edges
        values = np.zeros((4, len(dag.src)))
        values[2, ~self.cell] = 1.  # Propagate input slew across wires.
        if len(ix):
            x = self.loads[dag.src[ix] // 2, 3 * mode + 1 + dag.src[ix] % 2]
            y = self.loads[dag.dst[ix] // 2, 3 * mode]
            inputs = [torch.as_tensor(v, device=device) for v in (self.ids.astype(np.int64), x, y)]
            for j, tables in enumerate(self.tables):
                bank = TableBank(tables, device)
                _, dx, dy = bank(*inputs)
                values[2*j, ix] = dx.cpu().numpy()
                values[2*j+1, ix] = dy.cpu().numpy()
        if self.boundary_grad is not None:
            values[:, self.edge_count:] = self.boundary_grad[:, mode, :].T
        return values

    def analyze(self, check, period_ps=None, *, objective='wns', loads=None, delays=None, gradients=False, adjoint='native', device='cpu'):
        """Return a JSON-ready summary and arrays for a single setup or hold analysis.

        loads maps physical driver pin IDs to delta fF. delays maps snapshot RF
        edge IDs to delta ps. Each call starts from the same native snapshot.
        """
        if check not in ('setup', 'hold') or objective not in ('wns', 'tns'):
            raise ValueError('Unknown check or objective')
        if gradients and period_ps is None:
            period_ps = self._snapshot_period()
        if period_ps is not None and (not np.isfinite(period_ps) or period_ps <= 0):
            raise ValueError('Expected a positive clock period in ps')
        if adjoint not in ('native', 'graph') or (adjoint == 'native' and device != 'cpu'):
            raise ValueError('Use the graph adjoint for CUDA lookup-table derivatives')
        mode = int(check == 'hold')
        late = mode == 0
        mm = ('max', 'min')[mode]
        loads, delays = loads or {}, delays or {}
        for changes, count in ((loads, len(self.loads)), (delays, self.edge_count)):
            for i, delta in changes.items():
                if not isinstance(i, (int, np.integer)) or not 0 <= i < count or not np.isfinite(delta):
                    raise ValueError(f'Invalid perturbation {i} -> {delta} (expected ID 0..{count-1} and finite delta)')
        scales = {f'{kind}_{metric}': float(metric == objective)
                  for kind in ('setup', 'hold') for metric in ('tns', 'wns')}
        scales.update(hold_wns_tol=0., hold_tns_tol=0.)
        dag = self.dag
        roots, _, _, seeds, window = endpoint_data(self.ends, late, scales, period_ps, dag.n)
        at, mix = dag.forward(roots, self.delay[mode], late, window, smooth=gradients and adjoint == 'graph')
        observed = {}
        for row in self.ends:
            if row[0] == mm:
                node = 2 * int(row[1]) + int(row[2])
                observed[node] = min(observed.get(node, np.inf), float(row[3]))
        ep = np.array(list(observed), dtype=int)
        slack = np.array(list(observed.values()), dtype=float)
        before = slack.copy()
        after = slack.copy()
        arrays = dict(endpoint_rf=ep, physical_endpoint_rf=np.array(
            [self.endpoint_physical[node] for node in ep], dtype=int), arrival_ps=at)
        if gradients and adjoint == 'graph':
            gd, gt, gl = dag.reverse(seeds, mix, *self.partials(mode, device))
        tag_path = self.folder / (self.scene + '.tag_paths')
        if loads or delays or tag_path.is_file() or (gradients and adjoint == 'native'):
            # Zero size actions. All requested changes are direct electrical perturbations.
            none = np.empty(0, np.int32)
            empty = np.empty(0, np.float64)
            replay = Replay(dag, roots, self.delay[mode], late, mix, at, None, ep, slack,
                            scales, none, none, empty, empty, none, none, empty, first_order=False)
            boundaries = [(self.edge_count + e, *desc) for e, *desc in self.descriptors[mode]]
            engine = NonlinearReplay(replay, mode, self.loads, self.cell, self.edges, self.ids,
                                     none, self.tables, 0, boundaries)
            if gradients and adjoint == 'native':
                gd, gt, gl = engine.adjoint(seeds, window)
            if tag_path.is_file():
                engine.attach_tags(TaggedPaths(tag_path, replay, mm, 2 * len(self.loads)))
                before = engine.slacks()
            cap = (none, none, np.array(list(loads), np.int32), np.array(list(loads.values()), float))
            shift = (np.array(list(delays), np.int32), np.array(list(delays.values()), float))
            engine.gain([], permutation=cap, wire=shift)
            after = engine.slacks()
        if gradients:
            arrays.update(edge_src_rf=dag.src, edge_dst_rf=dag.dst, d_delay=gd, d_transition=gt, d_load=gl)
        arrays.update(anchor_slack_ps=before, slack_ps=after)
        summary = dict(check=check, physical_pins=len(self.loads), snapshot_rf_edges=self.edge_count,
                       cell_rf_edges=int(self.cell.sum()), matched_cell_rf_edges=len(self.edges),
                       matched_boundary_rf=self.boundary_counts,
                       endpoint_pins=len(set(ep // 2)), reachable_endpoint_rf=int(np.isfinite(at[ep]).sum()),
                       endpoint_rf=len(ep), anchor=timing_metrics(ep, before), predicted=timing_metrics(ep, after))
        if gradients:
            summary['gradient_period_ps'] = period_ps
        return summary, arrays
