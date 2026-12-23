"""Clock-tree placement checks that don't require a GPU or external RTL."""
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
