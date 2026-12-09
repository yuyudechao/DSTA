"""Compare a prepared session with fresh native STA after electrical edits."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from dsta.native_design import NativeSession
from examples.profile_designs import DESIGNS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--designs', nargs='+', default=DESIGNS)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    data = {}
    for name in args.designs:
        design = 'benchmarks/' + name
        session = NativeSession(design)
        nominal = session.evaluate(objective='wns')
        grad = nominal['gradients']
        net = grad['net_names'][max(range(len(grad['setup_dload'])), key=lambda i:abs(grad['setup_dload'][i]))]
        arc = int(grad['edge_ids'][max(range(len(grad['setup_ddelay'])), key=lambda i:abs(grad['setup_ddelay'][i]))])
        row = data[name] = dict(net=net, arc=arc, nominal=nominal['timing'])
        checks=[]
        for kind in ('edge_delays','loads','both'):
            wall = []
            for i in range(3):
                delta = (i+1)*0.0002
                changes = {}
                opts = []
                if kind in ('loads','both'):
                    changes['loads']={net:delta}
                    opts+=['--load',net,str(delta)]
                if kind in ('edge_delays','both'):
                    changes['edge_delays']={arc:delta}
                    opts+=['--native-edge-delay',str(arc),str(delta)]
                start = perf_counter()
                timing = session.evaluate(**changes)['timing']
                wall.append(perf_counter()-start)
            checks.append((kind,opts,timing))
            row[kind] = dict(wall_s=wall, last_delta=delta, fresh_and_prepared=timing)
        assert session.evaluate()['timing']==nominal['timing']
        del session
        # The comparison is sequential so both processes have the full device capacity.
        for kind,opts,timing in checks:
            reference = json.loads(subprocess.check_output([sys.executable,'-m','dsta','design',design,
                                                             '--backend','native',*opts]))['timing']
            if reference != timing:
                raise AssertionError((name,kind,reference,timing))
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(data,indent=2)+'\n')
        print(name,flush=True)

if __name__ == '__main__':
    main()
