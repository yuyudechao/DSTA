"""Analytic end-to-end test of the independent pipeline with no native timing files."""
from importlib.util import find_spec
from pathlib import Path
import json
import shutil
import tempfile
import unittest

import numpy as np


@unittest.skipUnless(find_spec('torch'), 'independent backend requires PyTorch')
class IndependentDesignTest(unittest.TestCase):
    def test_buffer_from_physical_netlist(self):
        from dsta.design_graph import DesignGraph
        from dsta.design_timing import DesignTimer
        from dsta.design_cli import load_calibration, save_calibration

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            platform = root/'pdk'
            for subdir in ('lef','lib/NLDM','util'):
                (platform/subdir).mkdir(parents=True)
            (root/'sdc').mkdir()
            (root/'benchmark.json').write_text(json.dumps(dict(
                platform='pdk', input_def='buf.def', corners=['TC'])))
            (platform/'util/setRC.tcl').write_text(
                'set_wire_rc -signal -resistance 0 -capacitance 0\n'
                'set_wire_rc -clock -resistance 0 -capacitance 0\n')
            lef = 'MACRO BUF\n SIZE 1 BY 1 ;\n'
            for pin in ('A','Y'):
                lef += f' PIN {pin}\n  RECT 0 0 1 1 ;\n END {pin}\n'
            (platform/'lef/asap7sc_test.lef').write_text(lef+'END BUF\n')
            fixture = Path(__file__).resolve().parents[1]/'examples/tiny/tiny.lib'
            shutil.copyfile(fixture, platform/'lib/NLDM/BUF_TT_test.lib')
            (root/'buf.def').write_text('''UNITS DISTANCE MICRONS 1000 ;
COMPONENTS 1 ;
- U BUF + PLACED ( 500 0 ) N ;
END COMPONENTS
PINS 3 ;
- CLK + DIRECTION INPUT + PLACED ( 0 0 ) N ;
- I + DIRECTION INPUT + PLACED ( 0 0 ) N ;
- O + DIRECTION OUTPUT + PLACED ( 1000 0 ) N ;
END PINS
NETS 3 ;
- clk ( PIN CLK ) + USE CLOCK ;
- input ( PIN I ) ( U A ) + USE SIGNAL ;
- output ( U Y ) ( PIN O ) + USE SIGNAL ;
END NETS
''')
            (root/'sdc/TC.sdc').write_text('''set period [expr 5*2]
create_clock -name clk -period $period [get_ports CLK]
create_clock -name vclk -period $period
set_input_delay 0 -clock vclk [all_inputs -no_clocks]
set_output_delay 12 -clock vclk [all_outputs]
''')
            graph = DesignGraph(root,'TC',1)
            timer = DesignTimer(graph,1)
            raw, grads, _ = timer.evaluate(objective='wns')
            np.testing.assert_allclose(raw['setup'],[-3.,-3.],atol=1.e-8)
            np.testing.assert_allclose(raw['hold'],[13.,13.],atol=1.e-8)
            # Exercise the same CLI backend that the default benchmark uses.
            from dsta.native_design import binary, extension, try_main
            if binary().is_file() and extension().devices():
                import contextlib, io
                from dsta.endpoint_report import read_slacks
                report = root/'endpoints.tsv'
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertTrue(try_main([str(root), '--cache-dir', str(root/'cache'),
                                              '--endpoints', str(report)]))
                native = read_slacks(report)
                for check in raw:
                    np.testing.assert_allclose([native[check]['O', rf] for rf in (0, 1)], raw[check])
                from dsta.native_design import NativeSession
                session = NativeSession(root, cache_dir=root/'cache')
                nominal = session.evaluate(objective='wns')
                self.assertEqual(nominal['timing'], session.evaluate(candidates='all')['timing'])
                self.assertEqual(nominal['timing'], session.evaluate(candidates=16)['timing'])
                gradients = nominal['gradients']
                load_id = list(gradients['net_names']).index('output')
                for step in (0.02, 0.002):
                    shifted = session.evaluate(loads={'output':step})
                    derivative = (shifted['timing']['setup']['wns_ps'] -
                                  nominal['timing']['setup']['wns_ps'])/step
                    self.assertAlmostEqual(derivative, -2.)
                    self.assertAlmostEqual(derivative, gradients['setup_dload'][load_id])
                with self.assertRaises((ValueError, RuntimeError)):
                    session.evaluate(edge_delays={-1:2.0})
                self.assertEqual(nominal['timing'], session.evaluate()['timing'])
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertTrue(try_main([str(root),'--gradients',str(root/'dense.npz'),
                                              '--cache-dir',str(root/'cache')]))
                with np.load(root/'dense.npz') as dense:
                    self.assertEqual(str(dense['model']), 'native_physical_v1')
                    self.assertEqual(len(dense['setup_ddelay']),len(dense['edge_src_rf']))
                    self.assertAlmostEqual(dense['setup_dload'][list(dense['net_names']).index('output')],-2.)
                    # Equal RF slacks make hard WNS nonsmooth. The chosen branch has
                    # slope -1 to the right and the other RF path wins on the left.
                    arc = next(int(i) for i in np.flatnonzero(dense['setup_ddelay'])
                               if dense['edge_delay_table'][i] >= 0)
                    center = nominal['timing']['setup']['wns_ps']
                    right = session.evaluate(edge_delays={arc:0.02})['timing']['setup']['wns_ps']
                    left = session.evaluate(edge_delays={arc:-0.02})['timing']['setup']['wns_ps']
                    self.assertAlmostEqual((right-center)/0.02, dense['setup_ddelay'][arc])
                    self.assertAlmostEqual(left,center)
                    self.assertEqual(nominal['timing'],session.evaluate()['timing'])
                # A load-independent Liberty arc drives a 100 um line with
                # 20 kOhm and 100 fF. Its far-end Elmore delay is 1000 ps.
                macro_lib = root/'constant.lib'
                macro_lib.write_text(fixture.read_text().replace('"2,6", "4,8"', '"2,2", "2,2"')
                                     .replace('"1,3", "1,3"', '"8,8", "8,8"'))
                rc_file = root/'line.tcl'
                rc_file.write_text('set_wire_rc -signal -resistance 0.2 -capacitance 1\n'
                                   'set_wire_rc -clock -resistance 0 -capacitance 0\n')
                net = (root/'buf.def').read_text().replace('U BUF + PLACED ( 500 0 )','U BUF + PLACED ( 0 0 )')
                net = net.replace('I + DIRECTION INPUT + PLACED ( 0 0 )','I + DIRECTION INPUT + PLACED ( 500 500 )')
                (root/'line.def').write_text(net.replace('1000 0 ) N','100500 500 ) N'))
                manifest = root/'line.json'
                manifest.write_text(json.dumps({'def':'line.def','wire_rc':'line.tcl','lef':['pdk/lef/*.lef'],
                                                'scenes':{'TC':{'sdc':'sdc/TC.sdc','liberty':['constant.lib']}}}))
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertTrue(try_main([str(manifest),'--endpoints',str(report),'--cache-dir',str(root/'cache')]))
                line = read_slacks(report)
                for rf in (0,1):
                    self.assertAlmostEqual(line['setup']['O',rf],-1004.,places=5)
                    self.assertAlmostEqual(line['hold']['O',rf],1014.,places=5)
                # Only V1 lies between the first routing layer and the
                # midpoint (M2). The driver's access adds 0.5 kOhm * 100 fF.
                (root/'stack.lef').write_text(
                    ''.join(f'LAYER {name}\n TYPE {kind} ;\nEND {name}\n' for name,kind in
                            [('M1','ROUTING'),('V1','CUT'),('M2','ROUTING'),('V2','CUT'),
                             ('M3','ROUTING'),('V3','CUT'),('M4','ROUTING')]))
                spec = json.loads(manifest.read_text())
                spec['lef'].append('stack.lef')
                manifest.write_text(json.dumps(spec))
                with rc_file.open('a') as stream:
                    stream.write('set_layer_rc -via V1 -resistance 0.5\nset_layer_rc -via V2 -resistance 99\n')
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertTrue(try_main([str(manifest),'--endpoints',str(report),'--cache-dir',str(root/'cache')]))
                line = read_slacks(report)
                for rf in (0,1):
                    self.assertAlmostEqual(line['setup']['O',rf],-1054.,places=5)
                    self.assertAlmostEqual(line['hold']['O',rf],1064.,places=5)
            self.assertAlmostEqual(grads['setup_dload'][graph.net_names.index('output')],-2.)
            shifted,_,_ = timer.evaluate(output_load=1.)
            np.testing.assert_allclose(shifted['setup'],[-5.,-5.],atol=1.e-8)
            offsets = {k:np.ones(len(v)) for k,v in raw.items()}
            path = root/'cal.json'
            save_calibration(path,timer,offsets)
            fixed,_,_ = timer.evaluate(output_load=1.,offsets=load_calibration(path,timer))
            np.testing.assert_allclose(fixed['setup'],[-4.,-4.],atol=1.e-8)
            data = json.loads(path.read_text())
            data['signature'] = 'different library'
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'different timing inputs'):
                load_calibration(path,timer)

            # Synthetic native observations shift only the cell delay by 2 ps.
            import gzip
            from dsta.layer_calibration import LayerCalibration, Observations, affine
            np.testing.assert_allclose(affine(np.array([1,2,3]),np.array([3,5,7])),[2,1,3])
            local = root/'local.tsv.gz'
            with gzip.open(local,'wt') as f:
                print('DSTA_LOCAL_3',graph.scene,graph.signature,sep='\t',file=f)
                for name in graph.names:
                    reference_slew = 4. if name in ('U/Y','O') else 0.
                    print('P',name,*([reference_slew]*4),*([3. if name in ('U/Y','O') else 0.]*4),sep='\t',file=f)
                for a,b,table in zip(graph.src,graph.dst,graph.dt):
                    delay = 3. if table>=0 else 0.
                    print('E',a,b,delay,delay,sep='\t',file=f)
            model = LayerCalibration(graph)
            fitted,_,_ = timer.evaluate(model=model,fit=Observations(local,graph))
            np.testing.assert_allclose(fitted['setup'],[-5.,-5.])
            model.save(path)
            replay = LayerCalibration.load(path,timer)
            shifted,grads,_ = timer.evaluate(model=replay,output_load=1.,objective='wns')
            np.testing.assert_allclose(shifted['setup'],[-7.,-7.])
            np.testing.assert_allclose(grads['setup_dload'][graph.net_names.index('output')],-2.)
            # Scale an internal cell-output arrival. The downstream port must
            # inherit both the perturbation and its derivative in the same pass.
            level = graph.level[graph.names.index('U/Y')]
            for rf in range(2):
                model.rows[f'max/{level}']['arrival'][rf][:2] = [2.,-3.]
            model.validate(timer)
            scaled,grads,_ = timer.evaluate(model=model,output_load=1.,objective='wns')
            np.testing.assert_allclose(scaled['setup'],[-9.,-9.])
            np.testing.assert_allclose(grads['setup_dload'][graph.net_names.index('output')],-4.)
            unchanged,_,_ = timer.evaluate(model=replay,output_load=1.)
            np.testing.assert_allclose(unchanged['setup'],[-7.,-7.])
            data = json.loads(path.read_text())
            data['signature'] = 'different design'
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'Incompatible'):
                LayerCalibration.load(path,timer)

            # Conditional arcs on the same RF pair share their source arrival.
            duplicates = root/'conditional.tsv.gz'
            shutil.copyfile(local,duplicates)
            edge = int(np.flatnonzero(graph.dt>=0)[0])
            with gzip.open(duplicates,'at') as f:
                print('E',graph.src[edge],graph.dst[edge],4.,2.,sep='\t',file=f)
            conditional = Observations(duplicates,graph)
            np.testing.assert_array_equal(conditional.delays[:,edge],[4.,2.])

            # Local threshold-crossing arc delays can be negative even when
            # the calibrated path delay remains positive.
            with gzip.open(local,'rt') as f:
                signed_rows = f.readlines()
            signed = root/'signed.tsv.gz'
            with gzip.open(signed,'wt') as f:
                for line in signed_rows:
                    fields = line.rstrip().split('\t')
                    if fields[0]=='E' and fields[3:] == ['3.0','3.0']:
                        line = '\t'.join(fields[:3]+['-0.5','-0.5'])+'\n'
                    f.write(line)
            signed_model = LayerCalibration(graph,local=True)
            values,_,_ = timer.evaluate(model=signed_model,fit=Observations(signed,graph))
            np.testing.assert_allclose(values['hold'],[11.5,11.5],atol=1e-8)

            local_model = LayerCalibration(graph,local=True)
            timer.evaluate(model=local_model,fit=Observations(local,graph))
            local_model.save(path)
            replay = LayerCalibration.load(path,timer)
            fixed,grad,_ = timer.evaluate(model=replay,output_load=1.,objective='wns')
            np.testing.assert_allclose(fixed['setup'],[-7.,-7.])
            self.assertAlmostEqual(grad['setup_dload'][graph.net_names.index('output')],-2.)
            side = root/json.loads(path.read_text())['local_file']
            with side.open('ab') as f:
                f.write(b'corrupt')
            with self.assertRaisesRegex(ValueError,'checksum'):
                LayerCalibration.load(path,timer)

            # A standalone manifest can use arbitrary scene names. Cache reuse
            # must follow content changes even when all input filenames persist.
            manifest = root/'design.json'
            manifest.write_text(json.dumps(dict(
                **{'def':'buf.def'},wire_rc='pdk/util/setRC.tcl',lef=['pdk/lef/*.lef'],
                scenes={'typ':{'liberty':['pdk/lib/NLDM/*.lib'],'sdc':'sdc/TC.sdc'}})))
            cache = root/'graphs'
            prepared = DesignGraph(manifest,'typ',1,cache_dir=cache)
            loaded = DesignGraph(manifest,'typ',1,cache_dir=cache)
            self.assertFalse(prepared.stats['cache_hit'])
            self.assertTrue(loaded.stats['cache_hit'])
            np.testing.assert_array_equal(prepared.src,loaded.src)
            import torch
            if torch.cuda.is_available():
                device_graph = DesignGraph(manifest,'typ',1,'cuda')
                cuda_timer = DesignTimer(device_graph,1,'cuda',inference_only=True)
                for key in ('src','dst','dt','st','wire','wire_r','level','cap'):
                    np.testing.assert_allclose(getattr(device_graph,key),getattr(prepared,key))
                cuda_model = LayerCalibration(device_graph,local=True)
                with gzip.open(local,'rt') as f:
                    obs = f.read().replace('DSTA_LOCAL_3\tTC\t','DSTA_LOCAL_3\ttyp\t',1)
                with gzip.open(local,'wt') as f:
                    f.write(obs)
                fitted,_,_ = cuda_timer.evaluate(model=cuda_model,fit=Observations(local,device_graph))
                value,_,_ = cuda_timer.evaluate(model=cuda_model)
                with_grad,deriv,_ = cuda_timer.evaluate(model=cuda_model,objective='wns')
                for check in ('setup','hold'):
                    np.testing.assert_allclose(value[check],with_grad[check],atol=1e-8)
                    np.testing.assert_allclose(value[check],fitted[check],atol=1e-8)
                np.testing.assert_allclose(deriv['setup_dload'][graph.net_names.index('output')],-2.)
            constraints = root/'sdc/TC.sdc'
            constraints.write_text(constraints.read_text().replace('5*2','6*2'))
            changed = DesignGraph(manifest,'typ',1,cache_dir=cache)
            self.assertFalse(changed.stats['cache_hit'])
            self.assertNotEqual(changed.signature,prepared.signature)

    def test_level_adjoint_accumulates_repeated_reads(self):
        import torch
        from dsta.level_adjoint import LevelArena
        x = torch.tensor([2., 3.], requires_grad=True)
        arena = LevelArena(torch.zeros(4))
        arena.write(torch.tensor([0,1]), x)
        a, = arena.gather(torch.tensor([0,0,1]))
        arena.write(torch.tensor([2,3]), torch.stack([a[0]+a[1], a[1]*a[2]]))
        out, = arena.finish()
        for index, expected in [(2,[2.,0.]), (3,[3.,2.]), (2,[2.,0.])]:
            grad, = torch.autograd.grad(out[index], x, retain_graph=True)
            np.testing.assert_array_equal(grad,expected)

    def test_clock_credit_and_gradients(self):
        import torch
        from types import SimpleNamespace
        from dsta.design_timing import DesignTimer, clock_paths
        # Two physical clock branches diverge at RF 2. The third endpoint is I/O.
        graph = SimpleNamespace(names=list('abcdef'),src=np.array([0,2,2,4,6]),
                                dst=np.array([2,4,6,8,10]),launch=np.array([0,0,0,1,1],bool),
                                checks=[('hold',8,4,0),('hold',10,6,0)])
        clock_ids,paths = clock_paths(graph,0,'cpu')
        timer = SimpleNamespace(clock_paths=paths,clock_id=0,check_indices={'hold':(torch.tensor([8,10,9]),)},
                                capture_ids={'hold':torch.tensor(clock_ids[[6,6,6]])})
        origins = torch.zeros(12,dtype=torch.long)
        origins[8],origins[10] = int(clock_ids[4]),int(clock_ids[6])
        early = torch.arange(12,dtype=torch.float64,requires_grad=True)
        late = 2*early.detach()
        credit = DesignTimer.clock_credit(timer,'hold',origins,early,late)
        np.testing.assert_array_equal(credit.detach(),[2.,6.,0.])
        credit.sum().backward()
        np.testing.assert_array_equal(early.grad.nonzero().flatten(),[2,6])
        np.testing.assert_array_equal(early.grad[[2,6]],[-1.,-1.])

    def test_liberty_capacitance_ranges(self):
        from dsta.forward_sta import load_tables
        fixture = Path(__file__).resolve().parents[1]/'examples/tiny/tiny.lib'
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp)/'caps.lib'
            lib.write_text(fixture.read_text().replace('direction : input;',
                'direction : input; capacitance : 3; rise_capacitance : 4; '
                'rise_capacitance_range (2, 5); fall_capacitance : 7;'))
            pins = {}
            load_tables([lib],pins=pins)
            self.assertEqual(pins['BUF','A'],('input',3.,(2.,4.,-1.,4.)))

    def test_liberty_quoted_delimiters(self):
        from dsta.liberty_syntax import entries
        text = 'label : "x;()"; area : 1\nvalue ("a)b", (nested)); group() { attr : "}"; }'
        attrs = dict(entries(text))
        self.assertEqual(attrs['area'],'1')
        self.assertEqual(attrs['label'],'x;()')
        self.assertEqual(attrs['value'],('complex','"a)b", (nested)'))
        self.assertEqual(dict(entries(attrs['group'].body)),{'attr':'}'})
        with self.assertRaisesRegex(ValueError,'Unterminated'):
            list(entries('label : "incomplete;'))

    def test_paths_reordered_after_clock_credit(self):
        import torch
        from types import SimpleNamespace
        from dsta.design_timing import DesignTimer, Tile
        tile = SimpleNamespace(nodes=torch.tensor([8]),slot=torch.tensor([0,0,0]))
        times = torch.tensor([[10.,13.],[10.5,14.],[11.,15.]],dtype=torch.float64)
        labels = torch.tensor([[1,3],[1,4],[2,5]])
        vals,tags = Tile.select_launches(tile,times,labels,False)
        np.testing.assert_array_equal(vals,[[10.,11.]])
        np.testing.assert_array_equal(tags,[[1,2]])
        timer = object.__new__(DesignTimer)
        timer.g = SimpleNamespace(names=list('abcdef'),sdc=SimpleNamespace(max_delays={},period=100.,
                                  uncertainty={'hold':0.},output_clock=0.,output_delay=0.))
        timer.clock_id,timer.cuda_layers = 0,None
        timer.clock_paths = torch.tensor([[-1,-1],[0,4],[0,6]])
        timer.check_indices = {'hold':(torch.tensor([8]),torch.tensor([4]),torch.tensor([0]))}
        timer.capture_ids = {'hold':torch.tensor([1])}
        timer.bank = lambda *args,**kw:(torch.zeros(1),)
        timer.pos,timer.selected=torch.empty(0,dtype=torch.long),torch.tensor([8])
        early,late=torch.zeros(12,dtype=torch.float64),torch.zeros(12,dtype=torch.float64)
        early[4],early[8],late[4]=4.,10.,10.
        other=torch.full((12,1),torch.inf,dtype=torch.float64)
        other[8]=11.
        origins=torch.zeros((12,2),dtype=torch.long)
        origins[8]=tags[0]
        early.requires_grad_()
        late.requires_grad_()
        other.requires_grad_()
        zeros=torch.zeros_like(early)
        slack=timer.endpoint_slack('hold',(early,zeros,origins,other),(late,zeros,None,None))
        np.testing.assert_array_equal(slack.detach(),[1.])
        slack.sum().backward()
        self.assertEqual(early.grad[8],0.)
        self.assertEqual(other.grad[8,0],1.)
        self.assertEqual(late.grad[4],-1.)
