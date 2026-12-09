"""Independent load and SDF perturbations on one buffer with electrically ideal wires."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from dsta.native_design import NativeSession

ROOT=Path(__file__).resolve().parents[1]
MASTER='BUFx2_ASAP7_75t_R'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--openroad',required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        platform=ROOT/'platform/asap7'
        tech=next((platform/'lef').glob('asap7_tech*.lef'))
        lef=next((platform/'lef').glob('*_R_*.lef'))
        lib=next((platform/'lib/NLDM').glob('*INVBUF_RVT_TT*'))
        (root/'design.json').write_text(json.dumps({'def':'input.def','wire_rc':'rc.tcl','lef':[str(lef)],
                'scenes':{'TC':{'sdc':'design.sdc','liberty':[str(lib)]}}}))
        (root/'rc.tcl').write_text('set_wire_rc -signal -resistance 0 -capacitance 0\nset_wire_rc -clock -resistance 0 -capacitance 0\n')
        (root/'input.def').write_text(f'''VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN probe ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 5000 5000 ) ;
COMPONENTS 1 ;
- U {MASTER} + PLACED ( 500 0 ) N ;
END COMPONENTS
PINS 3 ;
- CLK + NET clk + DIRECTION INPUT + PLACED ( 0 0 ) N ;
- I + NET input + DIRECTION INPUT + PLACED ( 0 0 ) N ;
- O + NET output + DIRECTION OUTPUT + PLACED ( 1000 0 ) N ;
END PINS
NETS 3 ;
- clk ( PIN CLK ) + USE CLOCK ;
- input ( PIN I ) ( U A ) + USE SIGNAL ;
- output ( U Y ) ( PIN O ) + USE SIGNAL ;
END NETS
END DESIGN
''')
        (root/'design.sdc').write_text('''create_clock -name clk -period 10 [get_ports CLK]
create_clock -name virt -period 10
set_input_delay 0 -clock virt [all_inputs -no_clocks]
set_output_delay 20 -clock virt [all_outputs]
set_input_transition 20 [all_inputs]
set_load 2 [all_outputs]
''')
        (root/'oracle.tcl').write_text(f'''read_lef {{{tech}}}
read_lef {{{lef}}}
read_liberty {{{lib}}}
read_def input.def
read_sdc design.sdc
set_load $::env(PROBE_CAP) [get_ports O]
if {{$::env(PROBE_SHIFT) != 0}} {{
    sta::find_requireds
    read_sdf edit.sdf
}}
set scene [sta::cmd_scene]
puts "PROBE [expr {{1e12*[sta::worst_slack_scene $scene max]}}]"
''')
        session=NativeSession(root)
        nominal=session.evaluate(objective='wns')
        grad=nominal['gradients']
        # Both RF IOPATHs receive the same SDF increment. The inactive RF arc
        # does not appear in the sparse gradient, so find both using the dense ABI.
        from dsta.native_design import inputs, extension
        net,_,rc,techpack,cfg,_,_=inputs(root,'TC',4,ROOT/'cache/graphs')
        cfg.update(dense_gradients=True,objective='wns')
        dense=extension().run(str(net),techpack,cfg,rc,4,8,0,'')['gradients']
        ids=[int(i) for i,t in enumerate(dense['edge_delay_table']) if t>=0]
        assert len(ids)==2
        capgrad=grad['setup_dload'][grad['net_names'].index('output')]
        arcgrad=sum(dense['setup_ddelay'][i] for i in ids)
        rows=[]
        for cap,shift in [(0.,0.),(.01,0.),(0.,.1),(-.01,-.1)]:
            (root/'edit.sdf').write_text(f'(DELAYFILE (SDFVERSION "3.0") (TIMESCALE 1ps) (CELL (CELLTYPE "{MASTER}") (INSTANCE U) (DELAY (INCREMENT (IOPATH A Y ({shift}:{shift}:{shift}) ({shift}:{shift}:{shift}))))))\n')
            proc=subprocess.run([args.openroad,'-exit','-no_init','oracle.tcl'],cwd=root,text=True,capture_output=True,
                env=dict(os.environ,PROBE_CAP=str(2+cap),PROBE_SHIFT=str(shift)))
            vals=[line for line in proc.stdout.splitlines() if line.startswith('PROBE ')]
            if proc.returncode or not vals: raise RuntimeError((proc.stdout+proc.stderr)[-4096:])
            ref=float(vals[0].split()[1])
            trial=session.evaluate(loads={'output':cap},edge_delays=dict.fromkeys(ids,shift))['timing']['setup']['wns_ps']
            if not rows: nominal_ref,nominal_native=ref,trial
            rows.append(dict(delta_ff=cap,delta_ps=shift,dsta=trial,opensta=ref,predicted_change=capgrad*cap+arcgrad*shift,
                             dsta_change=trial-nominal_native,opensta_change=ref-nominal_ref))
        # Exhaust all independent native delay coordinates and net loads in this fixture.
        fd=[]
        for key,ids,grads in [('edge_delays',range(len(dense['edge_src_rf'])),dense['setup_ddelay']),
                              ('loads',dense['net_names'],dense['setup_dload'])]:
            for i,coord in enumerate(ids):
                eps=.0002
                plus=session.evaluate(**{key:{coord:eps}})['timing']['setup']['wns_ps']
                # Tied hard branches are checked by their one-sided envelope.
                try: minus=session.evaluate(**{key:{coord:-eps}})['timing']['setup']['wns_ps']
                except RuntimeError as exc:
                    if 'Negative near-end' not in str(exc): raise
                    minus=None
                fd.append(dict(axis=key,coord=coord,analytic=float(grads[i]),right=(plus-nominal_native)/eps,
                               left=None if minus is None else (nominal_native-minus)/eps))
        args.output.write_text(json.dumps(dict(experiments=rows,exhaustive=fd),indent=2)+'\n')


if __name__=='__main__':
    main()
