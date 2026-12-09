import subprocess
import tempfile
import unittest
from pathlib import Path

from dsta.design_inputs import read_sdc


class RoundTwoTests(unittest.TestCase):
    def test_unsupported_sdc_semantics_fail_loudly(self):
        base=('create_clock -name ck -period 10 [get_ports CLK]\n'
              'create_clock -name vi -period 10\n'
              'set_input_delay 0 -clock vi [all_inputs -no_clocks]\n'
              'set_output_delay 0 -clock vi [all_outputs]\n')
        with tempfile.TemporaryDirectory() as temp:
            sdc=Path(temp)/'design.sdc'
            for statement in ['set_units -time ns','set_clock_gating_check -setup 2 [get_ports CLK]',
                              'set_false_path -through [get_ports CLK]',
                              'set_clock_groups -asynchronous -allow_paths -group ck -group vi',
                              'set_case_analysis 1 [get_ports X*]']:
                with self.subTest(statement=statement):
                    sdc.write_text(base+statement+'\n')
                    with self.assertRaises(ValueError): read_sdc(sdc)
            sdc.write_text(base+'set_units -time ps\nset_clock_gating_check -fall -hold 2.5\n')
            self.assertEqual(read_sdc(sdc).gating_edges,(('-fall','-hold','2.5'),))

    def test_liberty_three_valued_when(self):
        include=Path(__file__).resolve().parents[1]/'dsta'
        source=r'''
#include <cassert>
#include <cctype>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
using namespace std;
#include "liberty_condition.hpp"
int main() {
    unordered_map<string,int> pins{{"A",0},{"B",1},{"C",2}};
    int value[]={0,-1,1};
    auto get=[&](int id){return value[id];};
    assert(Condition("A & (B | C)",pins).evaluate(get)==0);
    assert(Condition("A' C",pins).evaluate(get)==1);
    assert(Condition("B ^ C",pins).evaluate(get)==-1);
    assert(Condition("!B | 1",pins).evaluate(get)==1);
    assert(Condition("A & C ^ C",pins).evaluate(get)==0);
    assert(Condition("0 + UNKNOWN",pins).evaluate(get)==-1);
    // XOR binds before AND in Liberty.
    value[1]=1;
    assert(Condition("A B ^ C",pins).evaluate(get)==0);
}
'''
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'test.cc').write_text(source)
            subprocess.run(['c++','-std=c++17','-I',str(include),str(root/'test.cc'),'-o',str(root/'test')],check=True)
            subprocess.run([str(root/'test')],check=True)

    def test_cuda_crpr_winner_and_ancestor(self):
        import ctypes
        import torch
        from dsta.design_cuda import BINARY
        if not torch.cuda.is_available() or not BINARY.exists(): self.skipTest('CUDA extension unavailable')
        # Rank zero arrives later but shares a 6 ps pessimistic clock segment.
        # Rank one loses before CRPR and wins after correction.
        def tensor(x,dtype): return torch.tensor(x,dtype=dtype,device='cuda').contiguous()
        i64=torch.int64
        pins=tensor([2],i64);capture=tensor([1],i64);paths=tensor([[-1],[0],[1]],i64)
        tags=tensor([[0,0],[0,0],[1,2]],i64)
        at=tensor([10.,3.,20.],torch.float64);ck=tensor([4.,3.,0.],torch.float64)
        extra=tensor([0.,0.,18.],torch.float64)
        out=tensor([0.],torch.float64);winner=tensor([[0,0]],torch.int32)
        fn=ctypes.CDLL(str(BINARY)).dsta_choose_record
        fn.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*9
        args=[pins,capture,paths,tags,at,ck,extra,out,winner]
        self.assertEqual(fn(1,2,1,1,1,1,*[x.data_ptr() for x in args]),0)
        self.assertEqual(out.item(),18.)
        self.assertEqual(winner.tolist(),[[1,-1]])
        # An equal corrected arrival retains the first rank deterministically.
        extra[-1]=14.
        self.assertEqual(fn(1,2,1,1,1,1,*[x.data_ptr() for x in args]),0)
        self.assertEqual(winner.tolist(),[[0,0]])


    def test_opposite_clock_edge_crpr_selects_smaller_spread(self):
        import ctypes
        import torch
        from dsta.design_cuda import BINARY
        if not torch.cuda.is_available() or not BINARY.is_file(): self.skipTest('CUDA unavailable')
        def ints(data): return torch.tensor(data, device='cuda', dtype=torch.int64)
        def doubles(data): return torch.tensor(data, device='cuda', dtype=torch.float64)
        fn=ctypes.CDLL(str(BINARY)).dsta_choose_phases
        fn.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*9+[ctypes.c_int]+[ctypes.c_void_p]*3
        data_pin=ints([2])
        # Path IDs 1 and -2 name the first nonempty launch/opposite capture chain.
        capture=ints([-2]);tags=ints([0,0,1,0]);source_path=ints([-1,-1,0,2])
        target_path=ints([-1,-1,1,3]);source_spread=doubles([0,0,0,11])
        at=doubles([0,0,30,0]);other=doubles([0,0,0,0]);extra=doubles([0])
        out=doubles([0]);choice=torch.zeros(2,device='cuda',dtype=torch.int32)
        arrays=[data_pin,capture,source_path,tags,at,other,extra,out,choice]
        for target,late,value,parent in [(4,1,26,-5),(15,1,19,2),(15,0,41,2)]:
            with self.subTest(target=target,late=late):
                target_spread=doubles([0,0,0,target])
                self.assertEqual(fn(1,1,2,1,1,late,*[x.data_ptr() for x in arrays],2,
                                    target_path.data_ptr(),source_spread.data_ptr(),target_spread.data_ptr()),0)
                self.assertEqual(out.item(),value)
                self.assertEqual(choice.tolist(),[0,parent])

    def test_gating_enable_contributes_slew_and_margin(self):
        import json
        from dsta.native_design import binary,extension,inputs
        if not binary().is_file() or not extension().devices(): self.skipTest('CUDA extension unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'design.json').write_text(json.dumps({'def':'in.def','wire_rc':'rc.tcl','lef':['g.lef'],
                    'scenes':{'TC':{'sdc':'in.sdc','liberty':['g.lib']}}}))
            (root/'rc.tcl').write_text('set_wire_rc -signal -resistance 0 -capacitance 0\nset_wire_rc -clock -resistance 0 -capacitance 0\n')
            (root/'g.lef').write_text('MACRO G\n SIZE 1 BY 1 ;\n'+''.join(
                f' PIN {pin}\n RECT 0 0 1 1 ;\n END {pin}\n' for pin in ('C','A','Y'))+'END G\n')
            fixture=(Path(__file__).resolve().parents[1]/'examples/tiny/tiny.lib').read_text()
            arc=fixture[fixture.index('      timing ()'):fixture.index('\n    }\n',fixture.index('      timing ()'))]
            clock=arc.replace('related_pin : "A"','related_pin : "C"').replace('"1,3", "1,3"','"5,5", "5,5"')
            enable=arc.replace('"1,3", "1,3"','"50,50", "50,50"')
            lib=fixture.replace('cell (BUF)','cell (G)').replace('pin (A) {','pin (C) { direction : input; }\n    pin (A) {')
            (root/'g.lib').write_text(lib.replace(arc,clock+'\n'+enable).replace('function : "A"','function : "A & C"'))
            (root/'in.def').write_text("""UNITS DISTANCE MICRONS 1000 ;
COMPONENTS 1 ;
- U G + PLACED ( 0 0 ) N ;
END COMPONENTS
PINS 3 ;
- CLK + DIRECTION INPUT + PLACED ( 0 0 ) N ;
- I + DIRECTION INPUT + PLACED ( 0 0 ) N ;
- O + DIRECTION OUTPUT + PLACED ( 0 0 ) N ;
END PINS
NETS 3 ;
- clk ( PIN CLK ) ( U C ) + USE CLOCK ;
- input ( PIN I ) ( U A ) + USE SIGNAL ;
- output ( U Y ) ( PIN O ) + USE CLOCK ;
END NETS
""")
            (root/'in.sdc').write_text("""create_clock -name clk -period 10 [get_ports CLK]
create_clock -name virt -period 10
set_input_delay 100 -clock virt [all_inputs -no_clocks]
set_output_delay 0 -clock virt [all_outputs]
set_clock_gating_check -fall -hold 2.5
""")
            net,_,rc,pack,cfg,_,_=inputs(root,'TC',1,root/'cache')
            cfg['trace_pins']={'U/A','U/Y'}
            result=extension().run(str(net),pack,cfg,rc,1,8,0,'')
            rows=result['trace']
            state=next(r for r in rows if r.get('pin')=='U/Y' and 'late' in r and r['phase']==0 and r['rf']==0)
            self.assertEqual(state['late_slew'],50.)
            self.assertLess(state['late'],10.)
            margins={r['rf']:r['margin'] for r in rows if r.get('pin')=='U/A' and r.get('check')=='hold'}
            self.assertEqual(margins,{0:0.,1:2.5})

            # A controlling zero propagates through U into V. D has a finite arrival,
            # but V/A cannot affect V/Y when V/C is zero.
            design=(root/'in.def').read_text().replace('COMPONENTS 1','COMPONENTS 2').replace(
                'END COMPONENTS','- V G + PLACED ( 0 0 ) N ;\nEND COMPONENTS').replace(
                'PINS 3','PINS 5').replace('END PINS','- D + DIRECTION INPUT + PLACED ( 0 0 ) N ;\n'
                '- MON + DIRECTION OUTPUT + PLACED ( 0 0 ) N ;\nEND PINS').replace(
                'NETS 3','NETS 5').replace('- output ( U Y ) ( PIN O ) + USE CLOCK ;',
                '- internal ( U Y ) ( V C ) + USE SIGNAL ;\n'
                '- active ( PIN D ) ( V A ) ( PIN MON ) + USE SIGNAL ;\n'
                '- output ( V Y ) ( PIN O ) + USE SIGNAL ;')
            (root/'in.def').write_text(design)
            with (root/'in.sdc').open('a') as sdc:
                sdc.write('set_case_analysis 0 [get_ports I]\n')
            net,_,rc,pack,cfg,_,_=inputs(root,'TC',1,root/'cache')
            cfg['trace_pins']={'V/A','V/Y'}
            rows=extension().run(str(net),pack,cfg,rc,1,8,0,'')['trace']
            late={r['pin']:r['late'] for r in rows if 'late' in r and not r['rf'] and not r['phase']}
            self.assertGreaterEqual(late['V/A'],100.)
            self.assertEqual(late['V/Y'],float('-inf'))
