"""Native placement, timing and pullback invariants on a short chain."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from dsta.native_design import NativeSession, binary, extension


ROOT = Path(__file__).resolve().parents[1]


class WaveformTest(unittest.TestCase):
    def test_coincident_poles_and_zero_near_cap(self):
        # Exercise the host implementation even on machines without CUDA.
        source = r'''
#include <cassert>
#include "rc_waveform.hpp"
using namespace rcmodel;
int main() {
    const double w=11., t=8., tau=4., h=1.e-5;
    auto load=ramp(t,w,tau);
    auto exact=cascade(load,load,tau,tau,t,w);
    auto a=ramp(t,w,tau-h), b=ramp(t,w,tau+h);
    double fd=((tau+h)*b.delay-(tau-h)*a.delay)/(2*h);
    assert(std::abs(exact.delay-fd)<1.e-6);
    auto gate=[](double c){return Result{10.+2.*c,20.+c};};
    Drive drive{};
    auto out=cell(gate,2.,2.,1.,.1,.5,.9,1.,drive);
    assert(drive.width>0. && std::isfinite(out.delay) && out.slew>0.);
    auto sink=wire(out.slew,drive.poles.slow,.1,.5,.9,1.,false,drive);
    assert(std::isfinite(sink.delay) && sink.delay>0. && sink.slew>=out.slew);
}
'''
        with tempfile.TemporaryDirectory() as folder:
            exe = Path(folder)/'check'
            subprocess.run(['c++', '-std=c++17', '-I', str(ROOT/'dsta'), '-x', 'c++', '-', '-o', str(exe)],
                           input=source, text=True, check=True)
            subprocess.run([str(exe)], check=True)


class NativeEdits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not binary().is_file() or not extension().devices():
            raise unittest.SkipTest('Native CUDA extension unavailable')
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = cls.root = Path(temp.name)
        (root/'design.json').write_text(json.dumps({
            'def': 'in.def', 'wire_rc': 'rc.tcl', 'lef': ['g.lef'],
            'scenes': {'TC': {'sdc': 'in.sdc', 'liberty': ['g.lib']}}}))
        (root/'rc.tcl').write_text('set_wire_rc -signal -resistance 0.05 -capacitance 0.1\n'
                                    'set_wire_rc -clock -resistance 0 -capacitance 0\n')
        (root/'in.sdc').write_text('''create_clock -name clk -period 10 [get_ports CLK]
create_clock -name virt -period 10
set_input_delay 0 -clock virt [all_inputs -no_clocks]
set_output_delay 25 -clock virt [all_outputs]
set_case_analysis 1 [get_ports EN]
''')
        fixture = (ROOT/'examples/tiny/tiny.lib').read_text()
        prefix, cell = fixture.split('  cell (BUF)')
        cell = cell.rsplit('}', 1)[0].replace('direction : input;', 'direction : input; capacitance : 0.2;')
        large = cell.replace('0.2;', '0.6;').replace('"2,6", "4,8"', '"1,4", "3,6"')
        wrong = cell.replace('function : "A"', 'function : "!A"')
        # EN=1 masks the slow conditional arc for arrival. Its slew still drives V.
        begin = cell.index('      timing ()')
        arc = cell[begin:cell.index('\n    }', begin)]
        disabled = arc.replace('related_pin', 'when : "!EN"; related_pin').replace(
            '"2,6", "4,8"', '"90,90", "90,90"').replace('"1,3", "1,3"', '"7,7", "7,7"')
        control = cell.replace(arc, arc+'\n'+disabled).replace('pin (A)', 'pin (EN) { direction : input; }\n    pin (A)')
        cells = {'BUF': cell, 'LARGE': large, 'WRONG': wrong, 'CONTROL': control}
        (root/'g.lib').write_text(prefix+''.join(f'  cell ({name}){body}' for name,body in cells.items())+'}\n')
        lef = ''
        for name in cells:
            width = 2 if name == 'LARGE' else 1
            lef += f'MACRO {name}\n SIZE {width} BY 1 ;\n'
            for pin in (['A','Y','EN'] if name=='CONTROL' else ['A','Y']):
                lef += f' PIN {pin}\n  RECT 0 0 1 1 ;\n END {pin}\n'
            lef += f'END {name}\n'
        (root/'g.lef').write_text(lef)
        cls.design = """UNITS DISTANCE MICRONS 1000 ;
COMPONENTS 3 ;
- U CONTROL + PLACED ( 0 0 ) N ;
- V BUF + PLACED ( 5000 1000 ) FN ;
- W BUF + PLACED ( 7000 1000 ) N ;
END COMPONENTS
PINS 4 ;
- CLK + DIRECTION INPUT + PLACED ( 0 0 ) N ;
- EN + DIRECTION INPUT + PLACED ( 0 0 ) N ;
- I + DIRECTION INPUT + PLACED ( 0 0 ) N ;
- O + DIRECTION OUTPUT + PLACED ( 9000 0 ) N ;
END PINS
NETS 6 ;
- clk ( PIN CLK ) + USE CLOCK ;
- en ( PIN EN ) ( U EN ) + USE SIGNAL ;
- input ( PIN I ) ( U A ) + USE SIGNAL ;
- branch ( U Y ) ( V A ) + USE SIGNAL ;
- link ( V Y ) ( W A ) + USE SIGNAL ;
- output ( W Y ) ( PIN O ) + USE SIGNAL ;
END NETS
"""
        (root/'in.def').write_text(cls.design)
        (root/'trial.def').write_text(cls.design.replace('V BUF', 'V LARGE').replace('5000 1000', '3800 900'))

    def session(self, **kwargs):
        return NativeSession(self.root, cache_dir=self.root/'cache', workers=1, **kwargs)

    def test_batch_bypass_direct_to_primary_input(self):
        from examples.benchmark_resident_batch import gradient_error
        path = self.root/'pi-buffer.def'
        path.write_text(self.design.replace('COMPONENTS 3 ;', 'COMPONENTS 4 ;\n- B BUF + PLACED ( 500 0 ) N ;')
                        .replace('NETS 6 ;', 'NETS 7 ;')
                        .replace('( PIN I ) ( U A )', '( PIN I ) ( B A ) + USE SIGNAL ;\n- old ( B Y ) ( U A )'))
        timer = self.session(def_path=path)
        bypass = dict(delete_buffers=['B'])
        opts = dict(objective='tns', gradient_format='indexed')
        base = timer.evaluate(**opts, reverse='resident', full=True)
        ref = timer.evaluate(**bypass, **opts, reverse='resident', full=True)
        self.assertNotEqual(base['timing'], ref['timing'])
        for repeat in range(2):
            rows = timer.evaluate_batch([bypass, {}, bypass], **opts)
            for row, expected in zip(rows, [ref, base, ref]):
                self.assertEqual(row['batch_path'], 'fused')
                self.assertEqual(row['candidate_cache_hit'], bool(repeat))
                self.assertEqual(row['timing'], expected['timing'])
                gradient_error(row['gradients'], expected['gradients'])

    def test_continuous_splits_over_bypass(self):
        from examples.benchmark_resident_batch import gradient_error
        a = dict(instance='a', master='BUF', net='branch', new_net='split',
                 sinks=['W/A'], position=(2500, 1000))
        b = dict(a, instance='b', net='split', new_net='tail', position=(3000, 1000))
        timer, ref = self.session(buffer_capacity=2), self.session(buffer_capacity=2)
        opts = dict(objective='tns', gradient_format='indexed')
        timer.evaluate(**opts, reverse='gpu_incremental')
        for inserts in [[], [a], [a, b], [a], [], [a, b], []]:
            edit = dict(delete_buffers=['V'], insert_buffers=inserts)
            row = timer.evaluate(**opts, **edit, reverse='gpu_incremental')
            fresh = ref.evaluate(**opts, **edit, reverse='resident', full=True)
            self.assertFalse(row['tns_cache_initialized'])
            self.assertEqual(row['timing'], fresh['timing'])
            gradient_error(row['gradients'], fresh['gradients'])

    def test_batch_independent_absolute_edits(self):
        a = dict(instance='new', master='BUF', net='branch', new_net='a',
                 sinks=['V/A'], position=(2500, 1000))
        b = dict(a, instance='next', master='LARGE', net='a', new_net='b', position=(3000, 1000))
        timer = self.session(buffer_capacity=2)
        ref = self.session(buffer_capacity=2)
        edge = timer.evaluate(objective='tns')['gradients']['edge_ids'][-1]
        trials = [{}, dict(resizes={'V': 'LARGE'}), dict(placements={'V': (4200, 950)}),
                  dict(insert_buffers=[a, b], loads={'b': .2}), dict(delete_buffers=['W']),
                  dict(insert_buffers=[a], delete_buffers=['W'], resizes={'V': 'LARGE'}),
                  dict(edge_delays={edge: 1.25}), dict(loads={'output': .15}), {}]
        self.assertEqual(timer.evaluate_batch([]), [])
        with self.assertRaises(ValueError):
            timer.evaluate_batch([dict(objective='wns')])
        with self.assertRaises(ValueError):
            timer.evaluate_batch(trials, batch_size=0)
        for width, chunk in [(1, 3), (8, 32), (3, 2)]:
            timer.evaluate(**trials[3])
            rows = timer.evaluate_batch(trials, candidates=width, batch_size=chunk, diagnostics=True)
            self.assertEqual(len(rows), len(trials))
            for result, edit in zip(rows, trials):
                self.assertEqual(result['batch_path'], 'fused')
                self.assertLessEqual(result['batch_trials'], chunk)
                expected = ref.evaluate(candidates=width, diagnostics=True, full=True, **edit)
                for key in ['timing', 'endpoint_slack_ps', 'pins', 'nets', 'rf_arcs', 'endpoint_pins']:
                    self.assertEqual(result[key], expected[key], (key, width, edit))
            reverse = timer.evaluate_batch(reversed(trials), candidates=width)
            self.assertEqual([x['timing'] for x in rows], [x['timing'] for x in reversed(reverse)])
        with self.assertRaises(RuntimeError):
            timer.evaluate_batch([trials[3], dict(insert_buffers=[a, dict(b, sinks=['BAD'])])])
        self.assertEqual(timer.evaluate(objective='tns')['gradients'],
                         ref.evaluate(objective='tns', full=True)['gradients'])

    def test_batch_tns_independent_gradients_and_graph_replay(self):
        import numpy as np
        from examples.benchmark_graph_batch import replace
        from examples.benchmark_resident_batch import gradient_error
        a = dict(instance='new', master='BUF', net='branch', new_net='a',
                 sinks=['V/A'], position=(2500, 1000))
        b = dict(a, instance='next', master='LARGE', net='a', new_net='b', position=(3000, 1000))
        ref = self.session(buffer_capacity=2)
        edge = ref.evaluate(objective='tns')['gradients']['edge_ids'][-1]
        changes = [{}, dict(resizes={'V': 'LARGE'}), dict(placements={'V': (4200, 950)}),
                   dict(insert_buffers=[a, b], loads={'b': .2}), dict(delete_buffers=['W']),
                   dict(insert_buffers=[a], delete_buffers=['W'], resizes={'V': 'LARGE'}),
                   dict(edge_delays={edge: 1.25}), dict(loads={'output': .15}), {}]
        for graph, width, chunk in [(True, 1, 3), (True, 8, 32), (True, 16, 32), (False, 3, 2)]:
            timer = self.session(buffer_capacity=2, cuda_graph=graph, record_predecessors=width in (8, 16))
            opts = dict(objective='tns', candidates=width)
            expected = [ref.evaluate(**edit, **opts, reverse='cpu', full=True, diagnostics=True,
                                     gradient_format='indexed') for edit in changes]
            timer.evaluate(**changes[3], **opts, reverse='gpu_incremental', gradient_format='delta')
            for fmt in ('indexed', 'delta', 'device'):
                rows = timer.evaluate_batch(changes, batch_size=chunk, gradient_format=fmt,
                                            diagnostics=True, **opts)
                if fmt == 'delta':
                    self.assertEqual(any(row['cuda_graph_replays'] for row in rows), graph)
                for row, full in zip(rows, expected):
                    self.assertEqual(row['batch_path'], 'fused')
                    self.assertTrue(row['gpu_endpoint_selection'])
                    self.assertEqual(row['endpoint_slack_ps'], full['endpoint_slack_ps'])
                    grad, target = row['gradients'], full['gradients']
                    if fmt == 'device':
                        for k, ids in [('dload', 'net_ids'), ('ddelay', 'edge_ids')]:
                            dense = grad[k].cpu().numpy()
                            truth = np.zeros_like(dense)
                            truth[:, target[ids]] = [target['setup_'+k], target['hold_'+k]]
                            np.testing.assert_allclose(dense, truth, atol=1.e-9, rtol=0.)
                    else:
                        if fmt == 'delta':
                            self.assertEqual(row['gradient_base'], 'nominal')
                            grad = replace(expected[0]['gradients'], grad)
                        self.assertLess(max(gradient_error(grad, target).values()), 1.e-9)
            restored = timer.evaluate(**opts, reverse='gpu_incremental', gradient_format='delta')
            self.assertTrue(restored['gradient_reset'])
            self.assertEqual(restored['gpu_updated_groups'], 0)
            gradient_error(restored['gradients'], expected[0]['gradients'])
        with self.assertRaisesRegex(RuntimeError, 'tns'):
            ref.evaluate_batch(changes, objective='wns')
        with self.assertRaisesRegex(RuntimeError, 'gradient_format'):
            ref.evaluate_batch(changes, objective='tns', gradient_format='named')

    def test_sparse_cuda_consumption_and_resident_inputs(self):
        import numpy as np
        import torch
        from examples.benchmark_graph_batch import replace, gradient_error
        timer, ref = self.session(), self.session()
        opts = dict(reverse='cpu', objective='tns', full=True, gradient_format='indexed')
        base = ref.evaluate(**opts)['gradients']
        edge = int(base['edge_ids'][-1])
        buf = dict(instance='B', master='BUF', net='branch', new_net='split',
                   sinks=['V/A'], position=(1800, 1000))
        changes = [dict(insert_buffers=[buf], loads={'split': .08}),
                   dict(delete_buffers=['W']), {}, dict(edge_delays={edge: 2.})]
        empty = timer.evaluate_sparse_batch([])
        self.assertEqual(empty.nnz, 0)
        self.assertEqual(tuple(empty.reduce(lambda *_: None).shape), (0, 2))
        self.assertEqual(timer.evaluate_sparse_batch([{}, {}]).nnz, 0)

        def weighted(g):
            result = np.zeros(2)
            for key, axis in [('net_ids', 'dload'), ('edge_ids', 'ddelay')]:
                for h, side in enumerate(('setup', 'hold')):
                    result[h] += np.dot(g[key]+1, g[side+'_'+axis])
            return result

        def check(batch):
            expected = [ref.evaluate(**edit, **opts) for edit in changes]
            for row, full in zip(batch.to_host(), expected):
                self.assertEqual(row['downloaded_gradient_rows'], 0)
                self.assertEqual(row['timing'], full['timing'])
                gradient_error(replace(base, row['gradients']), full['gradients'])
            for key in ('dload', 'ddelay'):
                owner, ids, values, delta = batch.column(key)
                self.assertTrue(all(x.is_cuda for x in (owner, ids, values, delta)))
                self.assertEqual(ids.dtype, torch.int64)
                self.assertEqual(values.dtype, torch.float64)
            reduced = batch.reduce(lambda ids, dx, axis: (ids[:, None]+1)*dx)
            np.testing.assert_allclose(reduced.cpu().numpy(),
                                       [weighted(x['gradients'])-weighted(base) for x in expected],
                                       atol=1.e-9, rtol=0.)

        with torch.cuda.stream(torch.cuda.Stream()):
            first = timer.evaluate_sparse_batch(changes, batch_size=2)
            check(first)
            snapshot = first.column('dload')[2].clone()
            self.assertTrue(all(not r['candidate_cache_hit'] for r in first.rows))
            changes[0]['loads']['split'] = .14
            changes[-1]['edge_delays'][edge] = -1.5
            second = timer.evaluate_sparse_batch(changes, batch_size=2)
            check(second)
            self.assertTrue(all(r['candidate_cache_hit'] and not r['candidate_assembled']
                                for r in second.rows))
            buf.update(master='LARGE', position=(2700, 990))
            third = timer.evaluate_sparse_batch(changes, batch_size=2)
            check(third)
            self.assertTrue(third.rows[0]['candidate_cache_hit'])
            self.assertTrue(third.rows[0]['candidate_assembled'])
            torch.testing.assert_close(snapshot, first.column('dload')[2])
        changes[0]['loads']['split'] = -100.
        with self.assertRaisesRegex(RuntimeError, 'capacitance'):
            timer.evaluate_sparse_batch(changes, batch_size=2)
        changes[0]['loads']['split'] = .14
        check(timer.evaluate_sparse_batch(changes, batch_size=2))
        buf['sinks'] = ['BAD']
        with self.assertRaises(RuntimeError):
            timer.evaluate_sparse_batch(changes, batch_size=2)
        gradient_error(timer.evaluate(objective='tns', reverse='gpu_incremental',
                                      gradient_format='indexed')['gradients'], base)

    @unittest.skipUnless((ROOT/'benchmarks/aes/input.def').is_file(), 'AES benchmark not prepared')
    def test_resident_reassemble_resizes_and_buffer_positions(self):
        from examples.benchmark_resident_candidates import resized, trials, replace, gradient_error
        timer = NativeSession(ROOT/'benchmarks/aes')
        ref = NativeSession(ROOT/'benchmarks/aes')
        opts = dict(reverse='cpu', objective='tns', full=True, gradient_format='indexed')
        base = ref.evaluate(**opts)['gradients']
        for i in (0, 1, 2):
            edits = resized(trials('aes'), i)
            result = timer.evaluate_sparse_batch(edits, batch_size=4)
            self.assertEqual(all(r['candidate_cache_hit'] for r in result.rows), i > 0)
            for row, edit in zip(result.to_host(), edits):
                full = ref.evaluate(**edit, **opts)
                self.assertEqual(row['timing'], full['timing'])
                gradient_error(replace(base, row['gradients']), full['gradients'])
        changed = timer.evaluate_sparse_batch(edits, candidates=4, batch_size=4)
        self.assertFalse(any(r['candidate_cache_hit'] for r in changed.rows))

    def test_resident_workspace_and_device_snapshots(self):
        import torch
        timer = self.session(record_predecessors=True)
        ref = self.session()
        edits = [dict(resizes={'V': 'LARGE'}), dict(delete_buffers=['V']), dict(loads={'output': .2}), {}]
        for obj in ['tns', 'wns']:
            for i, edit in enumerate(edits):
                expected = ref.evaluate(**edit, objective=obj, reverse='cpu', full=True)
                r = timer.evaluate(**edit, objective=obj, reverse='resident')
                self.assertEqual(r['timing'], expected['timing'])
                self.assertEqual(r['gradients'], expected['gradients'])
                self.assertEqual(r['downloaded_rf_pins'], 0)
                if i:
                    self.assertTrue(r['resident_workspace_reused'])
                with torch.cuda.stream(torch.cuda.Stream()):
                    snap = timer.evaluate(**edit, objective=obj, reverse='resident', gradient_format='device')
                self.assertEqual(snap['downloaded_gradient_rows'], 0)
                timer.evaluate(objective=obj, reverse='resident', candidates=4)
                for axis, key in [('dload', 'net_ids'), ('ddelay', 'edge_ids')]:
                    value = snap['gradients'][axis]
                    self.assertTrue(value.is_cuda)
                    g = expected['gradients']
                    target = torch.zeros(value.shape, dtype=torch.float64)
                    for h, check in enumerate(['setup', 'hold']):
                        target[h, g[key]] = torch.tensor(g[check+'_'+axis], dtype=torch.float64)
                    torch.testing.assert_close(value.cpu(), target)
        for options in [dict(reverse='auto'), dict(reverse='resident', diagnostics=True)]:
            with self.assertRaisesRegex(RuntimeError, 'Device gradients'):
                timer.evaluate(**options, objective='tns', gradient_format='device')

    def test_resident_delta_and_cpu_switch(self):
        path = self.independent_outputs(160)
        timer, ref = self.session(def_path=path), self.session(def_path=path)
        edits = [{}, dict(loads={'z18': .3}), dict(delete_buffers=['X18']), dict(loads={'z110': .4}), {}]
        snapshots = [{}, {}]
        for i, edit in enumerate(edits):
            row = timer.evaluate(**edit, objective='tns', reverse='resident', gradient_format='delta')
            self.assertEqual(row['gradient_reset'], i == 0)
            self.assertEqual(row['gradient_base_version'], i)
            expected = ref.evaluate(**edit, objective='tns', full=True)
            self.assertEqual(row['timing'], expected['timing'])
            for state, axis, key in zip(snapshots, ['dload', 'ddelay'], ['net_ids', 'edge_ids']):
                def items(g):
                    return zip(g[key], zip(g['setup_'+axis], g['hold_'+axis]))
                for k, v in items(row['gradients']):
                    if any(v):
                        state[k] = v
                    else:
                        state.pop(k, None)
                self.assertEqual(state, dict(items(expected['gradients'])))
            timer.evaluate_batch(edits)
        for backend in ['cpu', 'resident', 'auto']:
            self.assertTrue(timer.evaluate(objective='tns', reverse=backend,
                                           gradient_format='delta')['gradient_reset'])
        for full in [False, True]:
            self.assertTrue(timer.evaluate(objective='tns', reverse='resident', full=full,
                                           gradient_format='delta')['gradient_reset'])
        timer.evaluate(**edits[1], objective='tns', reverse='resident')
        timer.evaluate(**edits[2], objective='wns', reverse='resident')
        self.assertEqual(timer.evaluate(**edits[3], objective='tns')['gradients'],
                         ref.evaluate(**edits[3], objective='tns', full=True)['gradients'])

    def test_wire_delay_and_transition_from_distinct_arcs(self):
        from dsta.native_design import inputs
        from examples.benchmark_resident_batch import gradient_error
        import shutil
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for f in self.root.iterdir():
                if f.is_file():
                    shutil.copyfile(f, root/f.name)
            # At high R the fixed 7 ps arc gives Elmore delay, while the
            # other arc has a faster crossing and a slower receiver slew.
            rcfile = root/'rc.tcl'
            rcfile.write_text(rcfile.read_text().replace('0.05', '5.0'))
            net, _, rc, tech, cfg, _, _ = inputs(root, 'TC', 1, root/'cache')
            cfg.update(trace_pins={'U/Y', 'V/A'}, electrical='edge', graph_slew=True)
            trace = extension().run(str(net), tech, cfg, rc, 1, 16, 0, '')['trace']
            wire = next(r for r in trace if r.get('src') == 'U/Y')
            self.assertAlmostEqual(wire['late_delay'], 15.)
            self.assertGreater(wire['late_slew'], 21.)
            self.assertLess(wire['early_delay'], 11.)
            self.assertAlmostEqual(wire['early_slew'], 7.)
            timer = NativeSession(root, cache_dir=root/'cache', workers=1)
            base = timer.evaluate(objective='tns', reverse='cpu', full=True)['gradients']
            analytic = base['setup_dload'][base['net_names'].index('branch')]
            def tns(step):
                return timer.evaluate(loads={'branch': step})['timing']['setup']['tns_ps']
            self.assertAlmostEqual(analytic, (tns(1.e-5)-tns(-1.e-5))/2.e-5, places=4)
            edits = [dict(loads={'branch': .01}), dict(edge_delays={wire['arc']: .25}), {}]
            opts = dict(objective='tns', gradient_format='indexed')
            batch = timer.evaluate_batch(edits, **opts)
            for edit, row in zip(edits, batch):
                ref = timer.evaluate(**edit, **opts, full=True, reverse='cpu')
                for trial in (row, timer.evaluate(**edit, **opts, reverse='resident'),
                              timer.evaluate(**edit, **opts, reverse='gpu_incremental')):
                    self.assertEqual(trial['timing'], ref['timing'])
                    gradient_error(trial['gradients'], ref['gradients'])

    def test_disabled_when_is_electrical_only(self):
        from dsta.native_design import inputs
        net, _, rc, tech, cfg, _, _ = inputs(self.root, 'TC', 1, self.root/'cache')
        cfg['trace_pins'] = {'U/Y'}
        trace = extension().run(str(net), tech, cfg, rc, 1, 8, 0, '')['trace']
        state = next(r for r in trace if 'late' in r)
        self.assertLess(state['late'], 10.)
        self.assertEqual(state['late_slew'], 7.)

    @unittest.skipUnless((ROOT/'benchmarks/aes/input.def').is_file(), 'AES benchmark not prepared')
    def test_batch_real_endpoints_and_launch_width(self):
        from examples.benchmark_resident_batch import trials, gradient_error
        changes = trials('aes')[::3]
        timer = NativeSession(ROOT/'benchmarks/aes')
        for k in [1, 4, 9]:
            scores = timer.evaluate_batch(changes, candidates=k, diagnostics=True, batch_size=4)
            batch = timer.evaluate_batch(changes, candidates=k, diagnostics=True, batch_size=4, objective='tns')
            for j, edit in enumerate(changes):
                opts = dict(candidates=k, objective='tns' if j % 2 else 'wns', gradient_format='indexed')
                row = timer.evaluate(**edit, **opts, reverse='resident')
                ref = timer.evaluate(**edit, **opts, full=True, diagnostics=True, reverse='cpu')
                self.assertEqual(row['timing'], ref['timing'])
                self.assertEqual(scores[j]['endpoint_slack_ps'], ref['endpoint_slack_ps'])
                errors = gradient_error(row['gradients'], ref['gradients'])
                self.assertLess(max(errors.values()), 1.e-8)
                if opts['objective'] == 'tns':
                    self.assertEqual(batch[j]['endpoint_slack_ps'], ref['endpoint_slack_ps'])
                    gradient_error(batch[j]['gradients'], ref['gradients'])
                    grouped = timer.evaluate(**edit, **opts, reverse='gpu_incremental')
                    errors = gradient_error(grouped['gradients'], ref['gradients'])
                    self.assertLess(max(errors.values()), 1.e-8)

    @unittest.skipUnless((ROOT/'benchmarks/jpeg/input.def').is_file(), 'JPEG benchmark not prepared')
    def test_wide_candidate_fallback_isolated(self):
        from examples.benchmark_buffer_edits import edits
        from examples.benchmark_graph_batch import replace
        from examples.benchmark_resident_batch import gradient_error
        timer = NativeSession(ROOT/'benchmarks/jpeg')
        wide = dict(resizes={'_060649_': 'INVx2_ASAP7_75t_R'})
        local = edits('jpeg')['insert']
        results = timer.evaluate_batch([local, wide, local], diagnostics=True)
        self.assertEqual([r['batch_path'] for r in results], ['fused', 'wide', 'fused'])
        self.assertEqual(results[0]['endpoint_slack_ps'], results[2]['endpoint_slack_ps'])
        self.assertEqual(timer.evaluate()['scheduled_rf_pins'], 0)
        self.assertEqual(results[1]['endpoint_slack_ps'],
                         timer.evaluate(**wide, full=True, diagnostics=True)['endpoint_slack_ps'])
        opts = dict(objective='tns', gradient_format='indexed', reverse='cpu', full=True)
        base = timer.evaluate(**opts)
        rows = timer.evaluate_batch([local, wide, local], objective='tns', gradient_format='delta')
        device = timer.evaluate_sparse_batch([local, wide, local]).to_host()
        self.assertEqual(rows[1]['batch_path'], 'wide')
        self.assertEqual([row['candidate_cache_hit'] for row in device], [True, False, True])
        # A fallback turning local has to be classified again.
        changed = timer.evaluate_batch([local, {}, local], objective='tns')
        self.assertEqual([r['batch_path'] for r in changed], ['fused']*3)
        self.assertFalse(any(r['candidate_cache_hit'] for r in changed))
        for row, sparse, edit in zip(rows, device, [local, wide, local]):
            full = timer.evaluate(**edit, **opts)
            gradient_error(replace(base['gradients'], row['gradients']), full['gradients'])
            gradient_error(replace(base['gradients'], sparse['gradients']), full['gradients'])

    def test_rejected_trial_is_atomic(self):
        timer = self.session(record_predecessors=True)
        initial = timer.evaluate(objective='wns')
        edge = initial['gradients']['edge_ids'][-1]
        edit = {'edge_delays': {edge: 4.}}
        with self.assertRaisesRegex(RuntimeError, 'predecessor'):
            timer.evaluate(candidates=3, **edit)
        retry = timer.evaluate(**edit)
        self.assertNotEqual(initial['timing'], retry['timing'])
        self.assertEqual(retry['timing'], timer.evaluate(full=True, **edit)['timing'])
        for invalid in [dict(resizes={'V': 'WRONG'}), dict(placements={'missing': (0,0)}),
                        dict(resizes={'V': 'LARGE'}, loads={'branch': -100.})]:
            with self.assertRaises(RuntimeError):
                timer.evaluate(**invalid)
            self.assertEqual(timer.evaluate(**edit)['timing'], retry['timing'])

    def test_forward_screening_then_pullback(self):
        timer = self.session(record_predecessors=True)
        initial = timer.evaluate(objective='wns')
        grad = initial['gradients']
        edge = grad['edge_ids'][grad['dst_pin'].index('O')]
        loads = {'output': .1}
        first = timer.evaluate(loads=loads)
        args = dict(loads=loads, edge_delays={edge: .4})
        second = timer.evaluate(**args)
        last = timer.evaluate(**args, objective='wns', diagnostics=True)
        self.assertTrue(first['sparse_update'] and second['sparse_update'])
        self.assertEqual(last['scheduled_rf_pins'], 0)
        self.assertEqual(last['downloaded_rf_pins'], first['scheduled_rf_pins'])
        self.assertEqual(last['timing'], second['timing'])
        fresh = self.session(record_predecessors=True).evaluate(**args, objective='wns', diagnostics=True)
        for key in ('timing', 'gradients', 'phase_states', 'endpoint_states'):
            self.assertEqual(last[key], fresh[key], key)

    def test_rebuilt_def_gradients_and_undo(self):
        timer = self.session()
        base = timer.evaluate(objective='tns', diagnostics=True)
        edit = dict(resizes={'V': 'LARGE'}, placements={'V': (3800,900)})
        fresh = self.session(def_path=self.root/'trial.def')
        for obj in ['wns', 'tns']:
            for loads in [{'branch': .01}, {}, {'link': .03}]:
                args = dict(loads=loads, objective=obj, diagnostics=True)
                result = timer.evaluate(**edit, **args)
                expected = fresh.evaluate(full=True, **args)
                for key in ('timing', 'gradients', 'phase_states', 'endpoint_states'):
                    self.assertEqual(result[key], expected[key], key)
                self.assertNotEqual(base['timing'], result['timing'])
        gradient = timer.evaluate(**edit, objective='wns')['gradients']
        analytic = gradient['setup_dload'][gradient['net_names'].index('branch')]
        def wns(step):
            return timer.evaluate(**edit, loads={'branch': step})['timing']['setup']['wns_ps']
        self.assertAlmostEqual(analytic, (wns(.00001)-wns(-.00001))/.00002, places=5)
        self.assertEqual(timer.evaluate(candidates=4)['timing'], base['timing'])
        restored = timer.evaluate(objective='tns', diagnostics=True)
        for key in ('timing', 'gradients', 'phase_states', 'endpoint_states'):
            self.assertEqual(base[key], restored[key], key)

    def test_buffer_forest_and_relinked_def(self):
        from examples.benchmark_buffer_edits import compare
        a = dict(instance='A1', master='BUF', net='branch', new_net='a', sinks=['V/A'],
                 position=(2500, 1000), orientation='FS')
        b = dict(instance='B1', master='LARGE', net='a', new_net='b', sinks=['V/A'],
                 position=(3000, 1000))
        text = self.design.replace('COMPONENTS 3', 'COMPONENTS 5').replace(
            'END COMPONENTS', '- A1 BUF + PLACED ( 2500 1000 ) FS ;\n'
            '- B1 LARGE + PLACED ( 3000 1000 ) N ;\nEND COMPONENTS')
        text = text.replace('NETS 6', 'NETS 8').replace('( V A )', '( A1 A )').replace(
            'END NETS', '- a ( A1 Y ) ( B1 A ) + USE SIGNAL ;\n'
            '- b ( B1 Y ) ( V A ) + USE SIGNAL ;\nEND NETS')
        path = self.root/'chain.def'
        path.write_text(text)
        opts = dict(objective='tns', diagnostics=True)
        ref = self.session(def_path=path, buffer_capacity=0)
        expected = ref.evaluate(full=True, loads={'b': .12}, **opts)
        timer = self.session(buffer_capacity=2, record_predecessors=True)
        initial = timer.evaluate(**opts)
        timer.evaluate(insert_buffers=[a])
        timer.evaluate(insert_buffers=[a, b], loads={'b': .12})
        for backend in ('auto', 'gpu', 'cpu'):
            result = timer.evaluate(insert_buffers=[a, b], loads={'b': .12}, reverse=backend, **opts)
            compare(result, expected)
            self.assertIn('B1/Y', result['gradients']['src_pin'])
        grad = result['gradients']
        analytic = grad['setup_dload'][grad['net_names'].index('b')]
        def tns(step):
            trial = timer.evaluate(insert_buffers=[a, b], loads={'b': .12+step})
            return trial['timing']['setup']['tns_ps']
        self.assertAlmostEqual(analytic, (tns(1e-5)-tns(-1e-5))/2e-5, places=5)
        # Inserting upstream of an earlier trial buffer reverses slot order.
        upstream = dict(a, sinks=['B1/A'])
        downstream = dict(b, net='branch')
        changed = timer.evaluate(insert_buffers=[downstream, upstream], loads={'b': .12}, **opts)
        compare(changed, expected)
        restored = timer.evaluate(**opts)
        for key in ('timing', 'gradients', 'phase_states', 'endpoint_states'):
            self.assertEqual(initial[key], restored[key], key)

    def test_delete_chain_invalid_trial_and_slot_reuse(self):
        from examples.benchmark_buffer_edits import compare
        baseline = self.design.replace('COMPONENTS 3', 'COMPONENTS 1').replace('NETS 6', 'NETS 4')
        baseline = '\n'.join(line for line in baseline.splitlines()
                             if not line.startswith(('- V ', '- W ', '- link ', '- output ')))
        path = self.root/'bypass.def'
        path.write_text(baseline.replace('( V A )', '( PIN O )')+'\n')
        timer = self.session(buffer_capacity=1)
        opts = dict(objective='tns', diagnostics=True)
        ref = self.session(def_path=path, buffer_capacity=0).evaluate(full=True, **opts)
        for order in [['V', 'W'], ['W', 'V']]:
            compare(timer.evaluate(delete_buffers=order, **opts), ref)
        ins = dict(instance='new', master='BUF', net='branch', new_net='eco',
                   sinks=['O'], position=(5000, 1000))
        edit = dict(delete_buffers=['V', 'W'], insert_buffers=[ins])
        valid = timer.evaluate(**edit, **opts)
        for invalid in [dict(delete_buffers=['V', 'V']), dict(delete_buffers=['U']),
                        dict(delete_buffers=['V'], loads={'link': 1.}),
                        dict(insert_buffers=[ins, ins]), dict(insert_buffers=[dict(ins, net='clk')]),
                        dict(insert_buffers=[dict(ins, master='WRONG')]), dict(insert_buffers=[ins]),
                        dict(edit, loads={'eco': -100.}), dict(edit, resizes={'V': 'LARGE'})]:
            with self.assertRaises(RuntimeError):
                timer.evaluate(**invalid)
            retry = timer.evaluate(**edit, **opts)
            self.assertEqual(valid['timing'], retry['timing'])
            self.assertEqual(valid['gradients'], retry['gradients'])
            self.assertEqual(retry['reverse_endpoint_pins'], 0)
        compare(timer.evaluate(delete_buffers=['V', 'W'], **opts), ref)

    def test_tns_violation_disappears_and_returns(self):
        timer = self.session()
        args = dict(objective='tns', reverse='cpu')
        base = timer.evaluate(**args)
        edges = base['gradients']
        output = [e for e, pin in zip(edges['edge_ids'], edges['dst_pin']) if pin == 'O']
        self.assertTrue(output)
        # Both RF wires are consecutive in this fixture. Force a change in
        # the winning transition, then eliminate the setup violation.
        first = min(output) // 2 * 2
        for shift in [{first: 50.}, {first: -100., first+1: -100.}, {}]:
            got = timer.evaluate(edge_delays=shift, **args)
            full = self.session(buffer_capacity=0).evaluate(edge_delays=shift, full=True, **args)
            gpu = timer.evaluate(edge_delays=shift, objective='tns', reverse='gpu_incremental')
            self.assertEqual(gpu['gradients'], full['gradients'])
            self.assertEqual(got['timing'], full['timing'])
            self.assertEqual(got['gradients'], full['gradients'])
            if len(shift) == 2:
                self.assertEqual(got['timing']['setup']['tns_ps'], 0.)
        self.assertEqual(base['gradients'], got['gradients'])

    def test_gpu_tns_groups_deferred_edits_and_resets(self):
        from examples.benchmark_resident_batch import gradient_error
        path = self.independent_outputs(160)
        timer = self.session(def_path=path, record_predecessors=True)
        ref = self.session(def_path=path)
        opts = dict(objective='tns', reverse='gpu_incremental', gradient_format='indexed')
        with self.assertRaisesRegex(RuntimeError, 'tns'):
            timer.evaluate(objective='wns', reverse='gpu_incremental')
        base = timer.evaluate(**opts)
        self.assertTrue(base['tns_cache_initialized'])
        self.assertEqual(base['gpu_updated_groups'], base['gpu_total_groups'])
        self.assertGreater(base['gpu_group_rows'], 0)
        timer.evaluate(loads={'z1': .04})
        timer.evaluate(loads={'z31': .3}, objective='wns', reverse='resident')
        timer.evaluate_batch([dict(loads={'z110': .02}), {}])
        edit = dict(delete_buffers=['X72'], loads={'z1': .12})
        row = timer.evaluate(**edit, **opts)
        self.assertEqual(row['downloaded_rf_pins'], 0)
        self.assertTrue(row['incremental_reverse'])
        self.assertLess(row['gpu_updated_groups'], row['gpu_total_groups'])
        self.assertLess(row['gpu_path_terms'], base['gpu_path_terms'])
        full = ref.evaluate(**edit, objective='tns', reverse='cpu', full=True, gradient_format='indexed')
        self.assertEqual(row['timing'], full['timing'])
        self.assertLess(max(gradient_error(row['gradients'], full['gradients']).values()), 1.e-9)
        with self.assertRaises(RuntimeError):
            timer.evaluate(**opts, resizes={'X70': 'WRONG'})
        repeat = timer.evaluate(**edit, **opts)
        self.assertEqual(repeat['gpu_updated_groups'], 0)
        self.assertEqual(repeat['gpu_local_partials'], 0)
        for key in ('edge_ids', 'net_ids'):
            ids = repeat['gradients'][key]
            self.assertTrue((ids[1:] > ids[:-1]).all())
        timer.evaluate(candidates=4)
        self.assertTrue(timer.evaluate(**opts)['tns_cache_initialized'])
        self.assertTrue(timer.evaluate(**opts, full=True)['tns_cache_initialized'])
        timer.evaluate(objective='tns', reverse='cpu', loads={'z1': .13})
        self.assertTrue(timer.evaluate(**opts)['incremental_reverse'])

    def test_gpu_tns_delta_removals_and_device_export(self):
        from examples.benchmark_gpu_incremental import rebuild, sparse, gradient_error
        path = self.independent_outputs()
        timer, ref = self.session(def_path=path), self.session(def_path=path)
        opts = dict(reverse='gpu_incremental', objective='tns')
        buffer = dict(instance='A1', master='BUF', net='branch', new_net='a',
                      sinks=['V/A'], position=(2500, 1000))
        insert = dict(insert_buffers=[buffer])
        state, version = {}, 0
        for i, edit in enumerate([{}, insert, insert, {}, dict(delete_buffers=['X23']), {}]):
            row = timer.evaluate(**opts, gradient_format='delta', **edit)
            self.assertEqual(row['gradient_reset'], i == 0)
            self.assertEqual(row['gradient_base_version'], version)
            version = row['gradient_version']
            if i == 2:
                self.assertEqual(row['downloaded_gradient_rows'], 0)
            if i == 3:
                grad = row['gradients']
                self.assertTrue(any(e >= row['rf_arc_id_limit'] and not a and not b
                                    for e, a, b in zip(grad['edge_ids'], grad['setup_ddelay'], grad['hold_ddelay'])))
            rebuild(state, row)
            expected = ref.evaluate(objective='tns', reverse='cpu', gradient_format='indexed',
                                    full=True, **edit)
            self.assertLess(max(gradient_error(sparse(state), expected['gradients']).values()), 1.e-9)
        snap = timer.evaluate(**opts, gradient_format='device')
        self.assertEqual(snap['downloaded_gradient_rows'], 0)
        timer.evaluate(**insert, **opts, gradient_format='device')
        snapshot = sparse({k: v.cpu().numpy() for k, v in snap['gradients'].items()})
        self.assertLess(max(gradient_error(snapshot, expected['gradients']).values()), 1.e-9)
        for backend in ('gpu_incremental', 'resident', 'gpu_incremental', 'cpu', 'gpu_incremental'):
            r = timer.evaluate(reverse=backend, objective='tns', gradient_format='delta')
            self.assertTrue(r['gradient_reset'])

    def test_gpu_tns_delta_across_chunks(self):
        from examples.benchmark_gpu_incremental import rebuild, sparse, gradient_error
        from examples.benchmark_graph_batch import replace
        # Touch more than 256 groups in one sparse update and keep the
        # last group partially occupied. Undo must also clear its changes.
        path = self.independent_outputs(4129)
        timer, ref = self.session(def_path=path), self.session(def_path=path)
        opts = dict(reverse='gpu_incremental', objective='tns', gradient_format='delta')
        state = {}
        rebuild(state, timer.evaluate(**opts))
        edit = {f'z{i}': .1 for i in range(0, 4129, 16)}
        for loads in [edit, {}]:
            row = timer.evaluate(loads=loads, **opts)
            self.assertFalse(row['gradient_reset'])
            self.assertGreater(row['gpu_updated_groups'], 256)
            rebuild(state, row)
            full = ref.evaluate(loads=loads, objective='tns', full=True, gradient_format='indexed')
            self.assertEqual(row['timing'], full['timing'])
            self.assertLess(max(gradient_error(sparse(state), full['gradients']).values()), 1.e-9)
        rows = timer.evaluate_batch([dict(loads=edit), {}, dict(loads=edit)],
                                    objective='tns', gradient_format='delta')
        self.assertGreater(rows[0]['gpu_updated_groups'], 256)
        self.assertEqual(rows[1]['changed_gradient_rows'], 0)
        expected = ref.evaluate(loads=edit, objective='tns', full=True, gradient_format='indexed')
        for row in rows[::2]:
            gradient_error(replace(sparse(state), row['gradients']), expected['gradients'])

    def independent_outputs(self, count=72):
        text = self.design.replace('COMPONENTS 3', f'COMPONENTS {count+3}').replace(
            'PINS 4', f'PINS {2*count+4}').replace('NETS 6', f'NETS {2*count+6}')
        for i in range(count):
            text = text.replace('END COMPONENTS',
                                f'- X{i} BUF + PLACED ( 6000 0 ) N ;\nEND COMPONENTS')
            text = text.replace('END PINS', f'- I{i} + DIRECTION INPUT + PLACED ( 0 0 ) N ;\n'
                                f'- O{i} + DIRECTION OUTPUT + PLACED ( 9000 0 ) N ;\nEND PINS')
            text = text.replace('END NETS', f'- n{i} ( PIN I{i} ) ( X{i} A ) + USE SIGNAL ;\n'
                                f'- z{i} ( X{i} Y ) ( PIN O{i} ) + USE SIGNAL ;\nEND NETS')
        path = self.root/f'many{count}.def'
        path.write_text(text)
        return path

    def test_grouped_tns_deferred_edits_and_indexed_export(self):
        # Two dirty groups among five should stay below the broad-edit threshold.
        path = self.independent_outputs()
        timer = self.session(def_path=path)
        ref = self.session(def_path=path, buffer_capacity=0)
        timer.evaluate(objective='tns')
        timer.evaluate(loads={'z1': .1})
        timer.evaluate(loads={'z1': .1, 'z21': .02}, objective='wns')
        edit = dict(loads={'z1': .1, 'z21': .05}, objective='tns')
        r = timer.evaluate(**edit)
        self.assertTrue(r['incremental_reverse'])
        self.assertEqual(r['reverse_endpoint_pins'], 32)
        self.assertEqual(r['gradients'], ref.evaluate(**edit, full=True)['gradients'])
        indexed = timer.evaluate(gradient_format='indexed', diagnostics=True, **edit)
        self.assertEqual(indexed['reverse_endpoint_pins'], 0)
        for key, array in indexed['gradients'].items():
            self.assertEqual(array.tolist(), r['gradients'][key])
            array[:] = 0
        self.assertEqual(timer.evaluate(**edit)['gradients'], r['gradients'])
        wide = timer.evaluate(loads={f'z{i}': .2 for i in (1, 21, 38)}, objective='tns')
        self.assertFalse(wide['incremental_reverse'])
        self.assertEqual(wide['gradients'], ref.evaluate(
            loads={f'z{i}': .2 for i in (1, 21, 38)}, objective='tns', full=True)['gradients'])
        timer.evaluate(**edit)
        self.assertEqual(timer.evaluate(**edit)['reverse_endpoint_pins'], 0)
        changed = timer.evaluate(candidates=4, **edit)
        self.assertFalse(changed['incremental_reverse'])
        self.assertEqual(changed['gradients'], r['gradients'])

    @unittest.skipUnless((ROOT/'benchmarks/aes/input.def').is_file(), 'AES benchmark not prepared')
    def test_clock_buffer_edit_and_recovery(self):
        from examples.benchmark_buffer_edits import compare, edits, write_trial
        design = ROOT/'benchmarks/aes'
        original = (design/'input.def').read_text()
        timer = NativeSession(design)
        opts = dict(objective='tns', diagnostics=True)
        base = timer.evaluate(**opts)
        cases = [('aes-leaf-clock', 'insert'), ('aes-clock', 'insert'),
                 ('aes-clock', 'delete'), ('aes-clock', 'both')]
        for name, kind in cases:
            change = edits(name)[kind]
            path = self.root/(kind+'.def')
            write_trial(original, name, change, path)
            fresh = NativeSession(design, def_path=path, buffer_capacity=0)
            trial = timer.evaluate(**change, **opts)
            ref = fresh.evaluate(**opts, full=True)
            self.assertNotEqual(trial['timing'], base['timing'])
            if name == 'aes-leaf-clock':
                self.assertTrue(trial['sparse_update'])
                self.assertTrue(trial['incremental_reverse'])
            compare(trial, ref)
            compare(timer.evaluate(**change, reverse='gpu', **opts), ref)
            compare(timer.evaluate(**change, reverse='resident', **opts), ref)
            compare(timer.evaluate(**change, reverse='gpu_incremental', **opts), ref)
            screened = timer.evaluate_batch([{}, change, {}], diagnostics=True)
            self.assertEqual(screened[1]['batch_path'], 'clock')
            self.assertEqual(screened[1]['endpoint_slack_ps'], ref['endpoint_slack_ps'])
            self.assertEqual(screened[2]['timing'], base['timing'])
            from examples.benchmark_resident_batch import gradient_error
            from examples.benchmark_graph_batch import replace
            indexed = dict(objective='tns', gradient_format='indexed', full=True, reverse='cpu')
            nominal = timer.evaluate(**indexed)
            batch = timer.evaluate_batch([{}, change, {}], objective='tns', gradient_format='delta')
            self.assertEqual(batch[1]['batch_path'], 'clock')
            actual = replace(nominal['gradients'], batch[1]['gradients'])
            gradient_error(actual, timer.evaluate(**change, **indexed)['gradients'])
            packed = timer.evaluate_sparse_batch([{}, change, {}]).to_host()
            self.assertEqual(packed[1]['batch_path'], 'clock')
            gradient_error(replace(nominal['gradients'], packed[1]['gradients']), actual)
            compare(timer.evaluate(**opts), base)

    @unittest.skipUnless((ROOT/'benchmarks/aes/input.def').is_file(), 'AES benchmark not prepared')
    def test_combined_buffer_resize_and_screening(self):
        from examples.benchmark_buffer_edits import compare, edits, write_trial
        design = ROOT/'benchmarks/aes'
        original = (design/'input.def').read_text()
        updated = original.replace('- _25505_ INVx1_ASAP7_75t_R', '- _25505_ INVx2_ASAP7_75t_R')
        paths = self.root/'combined.def'
        combined = edits('aes')['both']
        write_trial(updated, 'aes', combined, paths)
        timer = NativeSession(design)
        opts = dict(objective='tns', diagnostics=True)
        base = timer.evaluate(**opts)
        loads = {'dsta_branch': .08}
        ref = NativeSession(design, def_path=paths, buffer_capacity=0).evaluate(
            loads=loads, full=True, **opts)
        for i in range(3):
            timer.evaluate(**edits('aes')['delete'])
            timer.evaluate(**edits('aes')['insert'], objective='wns')
            trial = timer.evaluate(**combined, loads=loads, resizes={'_25505_': 'INVx2_ASAP7_75t_R'}, **opts)
            compare(trial, ref)
            gpu = timer.evaluate(**combined, loads=loads, resizes={'_25505_': 'INVx2_ASAP7_75t_R'},
                                 reverse='gpu_incremental', **opts)
            compare(gpu, ref)
            compare(timer.evaluate(**opts), base)

    def test_incremental_endpoint_summary_and_deferred_winners(self):
        # Changes to separated blocks exercise ordered TNS prefix replay.
        path = self.independent_outputs(400)
        timer = self.session(def_path=path)
        full = self.session(def_path=path, buffer_capacity=0)
        initial = timer.evaluate()
        self.assertFalse(initial['incremental_endpoints'])
        a = dict(loads={'z0': .013, 'z273': .71})
        first = timer.evaluate(**a)
        self.assertEqual(first['evaluated_endpoint_pins'], 2)
        self.assertEqual(first['timing'], full.evaluate(**a, full=True)['timing'])
        self.assertEqual(timer.evaluate(**a)['evaluated_endpoint_pins'], 0)
        # An initial GPU-only score has no host winner records.
        first_tns = timer.evaluate(**a, objective='tns')
        self.assertFalse(first_tns['incremental_endpoints'])
        self.assertEqual(first_tns['timing'], first['timing'])
        b = dict(loads={'z0': .013, 'z273': .17, 'z399': .28})
        second = timer.evaluate(**b)
        self.assertEqual(second['evaluated_endpoint_pins'], 2)
        for opts in (b, a, {}, {'loads': {'z399': .07}}):
            for obj in ('tns', 'wns'):
                got = timer.evaluate(**opts, objective=obj, diagnostics=True)
                ref = full.evaluate(**opts, objective=obj, diagnostics=True, full=True)
                for key in ('endpoint_states', 'endpoint_slack_ps', 'timing', 'gradients'):
                    self.assertEqual(got[key], ref[key], key)
                self.assertTrue(got['incremental_endpoints'])
        changed = timer.evaluate(candidates=4, objective='tns')
        self.assertFalse(changed['incremental_endpoints'])
        self.assertEqual(initial['timing'], changed['timing'])

    def test_delta_reset_removed_coordinates_and_snapshots(self):
        path = self.independent_outputs()
        timer = self.session(def_path=path)
        ref = self.session(def_path=path)
        args = dict(objective='tns', gradient_format='delta')
        last = 0
        state = [dict(), dict()]
        def check(edit, reset=False):
            nonlocal last
            result = timer.evaluate(**edit, **args)
            self.assertEqual(result['gradient_reset'], reset)
            self.assertEqual(result['gradient_base_version'], 0 if reset else last)
            self.assertEqual(result['gradient_version'], last+1)
            last += 1
            got = result['gradients']
            actual = ref.evaluate(**edit, objective='tns', gradient_format='indexed', full=True)['gradients']
            for values, ids, axis in zip(state, ('net_ids', 'edge_ids'), ('dload', 'ddelay')):
                if reset:
                    values.clear()
                self.assertEqual(list(got[ids]), sorted(set(got[ids])))
                for i, x, y in zip(got[ids], got['setup_'+axis], got['hold_'+axis]):
                    if not reset:
                        self.assertNotEqual((x,y), values.get(i, (0.,0.)))
                    if x or y:
                        values[i]=(x,y)
                    else:
                        values.pop(i, None)
                self.assertEqual(values, dict(zip(actual[ids], zip(actual['setup_'+axis],
                                                                    actual['hold_'+axis]))))
            return got
        base = check({}, True)
        base['setup_ddelay'][:] = 99
        unchanged = check({})
        self.assertTrue(all(len(v)==0 for v in unchanged.values()))
        ins = dict(instance='extra', master='BUF', net='z2', new_net='branch2', sinks=['O2'],
                   position=(7200, 0))
        edit = dict(insert_buffers=[ins])
        timer.evaluate(**edit)
        timer.evaluate(**edit, objective='wns')
        added = check(edit)
        self.assertGreater(len(added['edge_ids']), 0)
        with self.assertRaises(RuntimeError):
            timer.evaluate(**args, loads={'missing': 1.})
        with self.assertRaises(RuntimeError):
            timer.evaluate(objective='wns', gradient_format='delta')
        removed = check({})
        self.assertTrue(any(not a and not b for a,b in zip(removed['setup_ddelay'], removed['hold_ddelay'])))
        check(dict(candidates=4), True)
        timer.evaluate(objective='tns')
        check({}, True)
        hard = timer.evaluate(full=True, **args)
        self.assertTrue(hard['gradient_reset'])
        again = timer.evaluate(**args)
        self.assertTrue(again['gradient_reset'])

    def test_parallel_group_ownership_and_cache_invalidation(self):
        path = self.independent_outputs(256)
        serial = self.session(def_path=path)
        parallel = NativeSession(self.root, def_path=path, workers=4, cache_dir=self.root/'cache')
        for changes in ({}, {'resizes': {f'X{i}': 'LARGE' for i in (0, 18, 37, 52)}},
                        {'loads': {f'z{i}': .13 for i in (5, 20, 39, 63)}}, {}):
            x, y = [t.evaluate(objective='tns', **changes) for t in (serial, parallel)]
            self.assertEqual(x['timing'], y['timing'])
            self.assertEqual(x['gradients'], y['gradients'])
            if changes:
                self.assertTrue(y['incremental_reverse'])
