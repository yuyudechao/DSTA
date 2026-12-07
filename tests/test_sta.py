"""Regression cases from the upstream timing kernels and standalone snapshot interface."""
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copytree
import unittest

import numpy as np

from dsta.analysis import TimingScene
from dsta.forward_sta import Table, condition
from dsta.graph_kernel import BINARY, DirtyReplay
from dsta.graph_replay import Replay
from dsta.graph_sta import TimingDAG
from dsta.nonlinear import NonlinearReplay


class ForwardTests(unittest.TestCase):
    def test_bilinear_and_extrapolation(self):
        x=np.array([2.,4.,9.]);y=np.array([1.,5.,10.])
        f=lambda a,b:3+2*a+5*b+0.7*a*b
        t=Table(x,y,f(x[:,None],y[None,:]))
        for a,b in [(2,1),(3,7),(0,0),(20,30),(9,10)]: self.assertAlmostEqual(t(a,b),f(a,b))

    def test_bad_axis_rejected(self):
        with self.assertRaises(ValueError):Table([1,1],[1,2],np.ones((2,2)))

    def test_condition_equivalence(self):
        self.assertEqual(condition('!A * B'),condition('B & ~A'))
        self.assertNotEqual(condition('A + B'),condition('A * B'))


class GraphBackendTests(unittest.TestCase):
    def test_slew_load_adjoint_on_reconvergence(self):
        # A tied diamond with a downstream slew-sensitive arc. Second
        # transition on each physical pin is isolated in this micrograph.
        src = np.array([0,0,2,4,6])
        dst = np.array([2,4,6,6,8])
        dag = TimingDAG(np.repeat([0,1,1,2,3],2),src,dst)
        delay = np.array([2.,3.,4.,3.,1.])
        roots = (np.array([0]),np.array([5.]))
        at, mix = dag.forward(roots,delay,True,.01)
        self.assertEqual(at[8],12.)
        seed = np.zeros(10)
        seed[8] = -1.
        dx = np.zeros(5)
        dx[-1] = 2.
        gd,gt,gl = dag.reverse(seed,mix,dx,np.ones(5),np.ones(5),np.ones(5))
        np.testing.assert_allclose(gd,[-.5,-.5,-.5,-.5,-1.])
        np.testing.assert_allclose(gt,[-1.,-1.,-1.,-1.,0.])
        self.assertEqual(gl[3],-3.)
        for i,g in enumerate(gd):
            step = np.eye(5)[i]*1e-5
            plus,_ = dag.forward(roots,delay+step,True,0.)
            minus,_ = dag.forward(roots,delay-step,True,0.)
            self.assertAlmostEqual(g,-(plus[8]-minus[8])/2e-5)
        at,_ = dag.forward(roots,delay-np.array([1,0,0,0,0]),False,0.)
        self.assertEqual(at[8],11.)


class DirtyReplayTest(unittest.TestCase):
    @unittest.skipUnless(BINARY.is_file(), 'build the optional CPU kernel with python -m dsta.graph_kernel')
    def test_alternative_winner_and_disconnected_tree(self):
        levels = np.repeat([0,0,1,2,1],2)
        dag = TimingDAG(levels,np.array([0,2,4,1]),np.array([4,4,6,8]))
        roots = (np.array([0,2,1]),np.array([10.,9.,5.]))
        d = np.array([2.,2.,3.,8.])
        for late in (False,True):
            a,w = dag.forward(roots,d,late,2.)
            r=Replay(dag,roots,d,late,w,a,[np.ones(4)]*4,
                     np.array([6,8]),np.array([-5.,4.]),{},None,None,None,None,None,None,None)
            k=DirtyReplay(r)
            for ix in (np.array([0]),np.array([],dtype=int)):
                load=np.array([0.,0.,.5,0.,0.])
                cell=np.full(len(ix),-3.)
                tran=np.full(len(ix),1.)
                np.testing.assert_array_equal(k.arrival(load,ix,cell,tran),r.dense_arrival(load,ix,cell,tran))
            self.assertLess(k.visited,2*dag.n)


class TransactionTests(unittest.TestCase):
    def model(self, late=True):
        # Two fanins compete in arrival and slew. A downstream arc's load
        # derivative changes at y=2. RF vertices of disconnected pins stay cold.
        dag=TimingDAG(np.repeat([0,0,1,2,3,0],2),np.array([0,2,4,6]),np.array([4,4,6,8]))
        roots=(np.array([0,2]),np.array([20.,10.]))
        delay=np.array([3.,3.,7.,1.])
        at,mix=dag.forward(roots,delay,late,10.)
        flat=lambda v:Table([0.,10.],[0.,4.],np.full((2,2),v))
        d=Table([0.,5.,15.],[0.,2.,4.],[[0.,2.,10.],[5.,7.,15.],[15.,17.,25.]])
        t=[flat(1.),flat(4.),flat(2.),flat(3.),flat(9.)]
        scales=dict(setup_wns=1.,setup_tns=0.,hold_wns=1.,hold_tns=0.,hold_wns_tol=0.,hold_tns_tol=0.)
        r=Replay(dag,roots,delay,late,mix,at,[np.zeros(4)]*4,np.array([8]),np.array([-50.]),scales,
                 np.array([0,1],np.int32),np.array([1,0],np.int32),[],[],np.array([2],np.int32),
                 np.array([3],np.int32),np.array([2.],np.float32))
        loads=np.ones((6,6))
        loads[2,[1,4]]=4. if late else 1.
        model=NonlinearReplay(r,int(not late),loads,np.array([1,1,1,0]),np.array([0,1,2]),
              np.array([0,1,2]),np.array([4,3]),([flat(3.),flat(3.),d,flat(0.),flat(18.)],t),3,[])
        return model

    def test_joint_interval_crossing_and_rollback(self):
        m=self.model()
        self.assertEqual(m.gain([]),0.)
        # Late: second arrival switches winner (10+18 > 20+3).
        # Its new 9 ps slew adds 5 ps at the next gate. Moving from 1 to
        # 3 fF crosses the breakpoint and adds another 5 ps.
        self.assertAlmostEqual(m.gain([0]),-10.)
        self.assertEqual(m.stats[2],1)
        self.assertAlmostEqual(m.gain([0,2]),-15.)
        self.assertLess(m.stats[0],12)
        self.assertAlmostEqual(m.gain([2]),-5.)
        self.assertEqual(m.gain([]),0.)
        self.assertEqual(m.stats[0],0)

    def test_early_slew_reselects_independently(self):
        m=self.model(False)
        # First arc becomes faster but its new 3 ps transition loses the
        # original 1 ps minimum. Early arrival still originates at fanin 2.
        self.assertAlmostEqual(m.gain([1]),2.)
        self.assertEqual(m.stats[2],0)
        self.assertEqual(m.gain([]),0.)

    def test_wire_delay_patch_propagates_and_restores(self):
        m = self.model()
        e = np.array([3], np.int32)
        self.assertAlmostEqual(m.gain([], wire=(e, np.array([2.5]))), -2.5)
        self.assertEqual(m.gain([]), 0.)

    def test_committed_delta_matches_full_evaluation_in_both_worklists(self):
        for mode in (0, 1, 2, 3):
            full, relative = self.model(), self.model()
            relative.strategy = mode
            self.assertEqual(relative.gain([0, 2], commit=True), full.gain([0, 2]))
            for ids in ([0], [2], [], [0, 2]):
                self.assertEqual(relative.gain(ids), full.gain(ids))
            self.assertEqual(relative.gain([], commit=True), 0.)
            self.assertEqual(relative.gain([]), 0.)
            self.assertEqual(relative.stats[0], 0)


class SnapshotTest(unittest.TestCase):
    def test_electrical_delta_and_native_anchor(self):
        folder = Path(__file__).resolve().parents[1] / 'examples/tiny'
        model = TimingScene(folder, 'TC', [folder/'tiny.lib'])
        for check, anchor, shifted, after_wns in [('setup', -2., -4., -4.), ('hold', -1., 1., 0.)]:
            result, values = model.analyze(check, 10., loads={2: 1.})
            self.assertEqual(result['endpoint_pins'], 1)
            self.assertEqual(result['anchor']['tns_ps'], anchor)
            self.assertEqual(result['predicted']['wns_ps'], after_wns)
            np.testing.assert_array_equal(values['slack_ps'], [shifted, shifted])
            _, baseline = model.analyze(check, 10.)
            np.testing.assert_array_equal(baseline['slack_ps'], [anchor, anchor])

    def test_native_adjoint_matches_small_load_step(self):
        folder = Path(__file__).resolve().parents[1] / 'examples/tiny'
        model = TimingScene(folder, 'TC', [folder/'tiny.lib'])
        for check, expected in [('setup', -2.), ('hold', 2.)]:
            _, values = model.analyze(check, gradients=True, loads={2: .01})
            self.assertAlmostEqual(values['d_load'][2], expected)
            slope = (values['slack_ps'] - values['anchor_slack_ps']) / .01
            np.testing.assert_allclose(slope, expected)

    def test_snapshot_clock_period_and_legacy_override(self):
        source = Path(__file__).resolve().parents[1] / 'examples/tiny'
        with TemporaryDirectory() as temp:
            folder = copytree(source, Path(temp)/'snapshot')
            clocks = folder/'TC.clocks'
            clocks.write_text('clk\t10\nvclk\t10\n')
            scene = TimingScene(folder, 'TC', [folder/'tiny.lib'])
            result, auto = scene.analyze('setup', gradients=True)
            _, explicit = scene.analyze('setup', 10., gradients=True)
            self.assertEqual(result['gradient_period_ps'], 10.)
            np.testing.assert_array_equal(auto['d_load'], explicit['d_load'])
            clocks.write_text('clk\t10\nslow\t20\n')
            with self.assertRaisesRegex(ValueError, 'multiple periods'):
                scene.analyze('setup', gradients=True)
            self.assertEqual(scene.analyze('setup', 20., gradients=True)[0]['gradient_period_ps'], 20.)
            clocks.unlink()
            with self.assertRaisesRegex(ValueError, 'No clock period'):
                scene.analyze('setup', gradients=True)
            self.assertEqual(scene.analyze('setup', loads={2: 1.})[0]['predicted']['wns_ps'], -4.)
            self.assertEqual(scene.analyze('setup', 10., gradients=True)[0]['gradient_period_ps'], 10.)
