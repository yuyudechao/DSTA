"""Post-CTS placement and edit checks with optional CUDA replay."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from dsta.design_inputs import read_rc

ROOT = Path(__file__).resolve().parents[1]


class PlacementTest(unittest.TestCase):
    def test_pin_access_stack(self):
        platform = ROOT/'platform/asap7'
        rc = platform/'util/setRC.tcl'
        lefs = [platform/'lef/asap7_tech_1x_201209.lef']
        # V2 through V4 in a placement SPEF produced with OpenDB's M2 default.
        new = read_rc(rc, technology_lefs=lefs, min_routing_layer=2)
        self.assertAlmostEqual(new['pin_access'], .0154)
        old = read_rc(rc, technology_lefs=lefs, min_routing_layer=1)
        self.assertAlmostEqual(old['pin_access'], .01585)
        with self.assertRaises(ValueError):
            read_rc(rc, technology_lefs=lefs, min_routing_layer=0)

    def test_closed_rectangle_visibility(self):
        # Compare the fast neighbor sweep with a brute-force closed-box test.
        source = r"""
#include "steiner_rc.hpp"
#include <cassert>
#include <random>
#include <set>
using namespace placement;
int main() {
    std::mt19937 gen(27);
    for (int trial=0; trial<300; ++trial) {
        std::vector<Point> pts;
        int n=4+gen()%45;
        for (int i=0;i<n;i++)
            pts.push_back({int(gen()%9)-4,int(gen()%12)-6});
        std::vector<int> ids(n), rep(n);
        std::iota(ids.begin(),ids.end(),0);
        std::stable_sort(ids.begin(),ids.end(),[&](int i,int j){
            return std::tie(pts[i].x,pts[i].y) < std::tie(pts[j].x,pts[j].y);
        });
        auto edges=neighbors_of(pts,ids);
        for (int i=0;i<n;i++)
            rep[i]=std::find(pts.begin(),pts.end(),pts[i])-pts.begin();
        for (int i=0;i<n;i++) {
            std::set<int> expected;
            for (int j=0;j<n;j++) if (i!=j) {
                if (pts[i]==pts[j]) {
                    if (i==rep[i] || j==rep[j]) expected.insert(j);
                    continue;
                }
                if (i!=rep[i] || j!=rep[j]) continue;
                bool clear=true;
                for (int k=0;k<n;k++) if (rep[k]==k && k!=i && k!=j) {
                    if (distance(pts[i],pts[k])+distance(pts[k],pts[j])==
                        distance(pts[i],pts[j])) clear=false;
                }
                if (clear) expected.insert(j);
            }
            std::sort(edges[i].begin(),edges[i].end());
            assert(std::equal(edges[i].begin(),edges[i].end(),expected.begin(),expected.end()));
        }
    }
}
"""
        with tempfile.TemporaryDirectory() as folder:
            exe = Path(folder)/'neighbors'
            subprocess.run(['c++', '-std=c++17', '-I', str(ROOT/'dsta'), '-x', 'c++', '-', '-o', str(exe)],
                           input=source, text=True, check=True)
            subprocess.run([str(exe)], check=True)


class EditTest(unittest.TestCase):
    def test_continuous_edit_route(self):
        from examples.postcts.round_cases import edits, STATES
        from examples.postcts.round_sweep import ORDER, BACK
        from examples.postcts.round_walk import neighbors
        plan = dict(size=dict(resizes={'u': 'A'}), second={'v': 'B'},
                    insert=dict(insert_buffers=[{'net': 'x'}]), chain={'net': 'y'},
                    bypass=dict(delete_buffers=['b']))
        self.assertEqual(len(set(STATES)), 16)
        self.assertEqual(BACK, ORDER[-2::-1]+(0,))
        for current, nxt in zip(STATES, ORDER):
            self.assertIn(nxt, neighbors(current))
            self.assertFalse(nxt & 8 and not nxt & 2)
            a, b = edits(plan, current), edits(plan, nxt)
            self.assertEqual(sum(a[k] != b[k] for k in a), 1)
        self.assertEqual(edits(plan, 31), dict(resizes={'u': 'A', 'v': 'B'},
                         insert_buffers=[{'net': 'x'}, {'net': 'y'}], delete_buffers=['b']))
        self.assertFalse(any(edits(plan, 0).values()))

    def test_independent_def_edits(self):
        from examples.postcts.edit_cases import records, rewrite
        text = """COMPONENTS 3 ;
    - g INVx1_ASAP7_75t_R + PLACED ( 0 0 ) N ;
    - b BUFx4_ASAP7_75t_R + SOURCE TIMING + PLACED ( 200 0 ) FS ;
    - h INVx1_ASAP7_75t_R + PLACED ( 400 0 ) N ;
END COMPONENTS
NETS 3 ;
    - source ( g Y ) ( b A ) + USE SIGNAL ;
    - branch ( h A )
      ( b Y ) + USE SIGNAL ;
    - unused + USE SIGNAL ;
END NETS
"""
        cells, nets = records(text)
        plan = dict(source='source', out='branch', bypass=dict(delete_buffers=['b']),
                    size=dict(resizes={'g': 'INVx2_ASAP7_75t_R'}),
                    insert=dict(insert_buffers=[dict(instance='extra', master='BUFx2_ASAP7_75t_R',
                                                     net='branch', new_net='added', sinks=['h/A'],
                                                     position=[300, 0])]))
        new_cells, new_nets = records(rewrite(text, cells, nets, plan, 'bypass'))
        self.assertEqual(set(new_cells), {'g', 'h'})
        self.assertEqual(new_nets['source'][1], [('g', 'Y'), ('h', 'A')])
        self.assertNotIn('branch', new_nets)
        new_cells, new_nets = records(rewrite(text, cells, nets, plan, 'insert'))
        self.assertEqual(new_cells['extra'][1:3], (300, 0))
        self.assertEqual(new_nets['added'][1], [('extra', 'Y'), ('h', 'A')])
        self.assertEqual(new_nets['branch'][1], [('extra', 'A'), ('b', 'Y')])
        new_cells, new_nets = records(rewrite(text, cells, nets, plan, 'size'))
        self.assertEqual(new_cells['g'][0], 'INVx2_ASAP7_75t_R')
        self.assertEqual(new_nets, nets)

    @unittest.skipUnless((ROOT/'benchmarks/jpeg/input.def').is_file(), 'JPEG benchmark not prepared')
    def test_replay_wide_scalar_cone(self):
        from dsta.native_design import NativeSession, binary, extension
        from examples.benchmark_resident_batch import gradient_error
        if not binary().is_file() or not extension().devices():
            self.skipTest('Native CUDA extension unavailable')
        edit = dict(resizes={'_060649_': 'INVx2_ASAP7_75t_R'})
        opts = dict(objective='tns', reverse='gpu_incremental', gradient_format='indexed')
        timer = NativeSession(ROOT/'benchmarks/jpeg', allow_wide_cones=True)
        initial = timer.evaluate(**opts)
        self.assertFalse(initial['sparse_update'])
        inc = timer.evaluate(**edit, **opts)
        self.assertTrue(inc['sparse_update'])
        self.assertFalse(inc['tns_cache_initialized'])
        undo = timer.evaluate(**opts)
        self.assertEqual(initial['timing'], undo['timing'])
        gradient_error(undo['gradients'], initial['gradients'])
        full = timer.evaluate(**edit, full=True, objective='tns', reverse='resident', gradient_format='indexed')
        self.assertFalse(full['sparse_update'])
        self.assertEqual(inc['timing'], full['timing'])
        gradient_error(inc['gradients'], full['gradients'])
