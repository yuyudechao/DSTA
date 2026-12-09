"""Replay selected AES clock-branch IOPATH increments in both engines."""
import argparse
import json
import os
import re
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from dsta.native_design import NativeSession


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--openroad', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    session = NativeSession('benchmarks/aes')
    env = dict(os.environ, DSTA_DESIGN='aes', DSTA_SCENE='TC')
    def oracle(extra):
        raw = subprocess.check_output([args.openroad,'-no_init','-exit','examples/native_design.tcl'],
                                      env=dict(env, **extra), text=True)
        row = next(s for s in raw.splitlines() if s.startswith('DSTA_NATIVE '))
        return dict(zip(('setup_wns','setup_tns','hold_wns','hold_tns'),map(float,row.split()[2:])))
    baseline = oracle({})
    data = dict(opensta_nominal=baseline, dsta_nominal=session.evaluate()['timing'], edits=[])
    with TemporaryDirectory() as folder:
        target = Path(folder)
        dense = target/'arcs.npz'
        subprocess.run([sys.executable,'-m','dsta','design','benchmarks/aes','--gradients',str(dense)],
                       stdout=subprocess.DEVNULL,check=True)
        with np.load(dense) as g:
            names, src, dst = g['pin_names'], g['edge_src_rf'], g['edge_dst_rf']
            for check, inst in [('setup','clkbuf_2_1_0_clk'),('hold','clkbuf_leaf_10_clk')]:
                ids = np.flatnonzero((names[src//2]==inst+'/A') & (names[dst//2]==inst+'/Y'))
                gradient = g[check+'_ddelay'][ids].sum()
                assert gradient != 0 and len(ids)==2
                delta = float(np.sign(gradient)*0.2)
                sdf = target/'branch.sdf'
                sdf.write_text(Path('examples/clock_branch_plus_5ps.sdf').read_text()
                               .replace('clkbuf_2_3_0_clk',inst).replace('5:5:5',f'{delta}:{delta}:{delta}'))
                gold = oracle(dict(DSTA_REFERENCE_SDF=str(sdf)))
                moved = session.evaluate(edge_delays={int(i):delta for i in ids})['timing']
                data['edits'].append(dict(check=check,instance=inst,rf_ids=ids.tolist(),change_ps=delta,
                                          predicted_wns_gain=gradient*delta,opensta=gold,dsta=moved))
            # Choose a non-clock data arc with a nonzero setup-WNS subgradient.
            # Apply the IOPATH to every RF alternative of the same pin pair.
            text=Path("benchmarks/aes/input.def").read_text().split("END COMPONENTS",1)[0]
            masters=dict(re.findall(r"^\s*-\s+(\S+)\s+(\S+)\s+\+",text,re.M))
            for e in np.flatnonzero(g['setup_ddelay']):
                src_name,dst_name=names[src[e]//2],names[dst[e]//2]
                if g['edge_delay_table'][e]<0 or '/' not in src_name: continue
                inst,fr=src_name.rsplit('/',1);other,to=dst_name.rsplit('/',1)
                if inst!=other or 'clk' in inst.lower() or inst not in masters or fr in ('CLK','CK'): continue
                ids=np.flatnonzero((names[src//2]==src_name)&(names[dst//2]==dst_name))
                gradient=float(g['setup_ddelay'][ids].sum())
                if not gradient: continue
                delta=float(np.sign(gradient)*.1)
                sdf=target/'data.sdf'
                sdf.write_text(f'(DELAYFILE (SDFVERSION "3.0") (TIMESCALE 1ps) (CELL (CELLTYPE "{masters[inst]}") (INSTANCE {inst}) (DELAY (INCREMENT (IOPATH {fr} {to} ({delta}:{delta}:{delta}) ({delta}:{delta}:{delta}))))))\n')
                gold=oracle({'DSTA_REFERENCE_SDF':str(sdf)})
                moved=session.evaluate(edge_delays={int(i):delta for i in ids})['timing']
                data['edits'].append(dict(check='setup',instance=inst,kind='data_iopath',rf_ids=ids.tolist(),change_ps=delta,
                                          predicted_wns_gain=gradient*delta,opensta=gold,dsta=moved))
                break
            else: raise AssertionError('No active data IOPATH')
        for flag, val, override in [('--input-slew',12,'DSTA_REFERENCE_INPUT_PS'),
                                    ('--output-load',2,'DSTA_REFERENCE_OUTPUT_FF')]:
            # The boundary in the reference is absolute. AES declares no external output capacitance.
            dsta=json.loads(subprocess.check_output([sys.executable,'-m','dsta','design','benchmarks/aes',
                                                    flag,str(val)]))['timing']
            data['edits'].append(dict(boundary=flag,value=val,opensta=oracle({override:str(val)}),dsta=dsta))
    args.output.write_text(json.dumps(data,indent=2)+'\n')

if __name__ == '__main__':
    main()
