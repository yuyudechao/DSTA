"""Measure endpoint equality across launch widths in independent native processes."""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from examples.profile_designs import DESIGNS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--designs', nargs='+', default=DESIGNS)
    parser.add_argument('--widths', nargs='+', default=['1','2','4','8','16','32','all'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = {}
    for design in args.designs:
        row = rows[design] = {}
        for width in args.widths:
            with tempfile.TemporaryDirectory() as temp:
                ep = Path(temp)/'endpoints.tsv'
                cmd = [sys.executable, '-m', 'dsta', 'design', 'benchmarks/'+design,
                       '--backend','native','--candidates',width,'--endpoints',str(ep),
                       '--compare',str(Path('results')/design/'reference/TC.default.tsv')]
                t = perf_counter()
                result = subprocess.run(cmd, capture_output=True)
                elapsed = perf_counter()-t
                if result.returncode:
                    error=result.stderr.decode()
                    if 'out of memory' not in error.lower() and result.returncode!=-9:
                        raise RuntimeError(error)
                    row[width]=dict(error='capacity',returncode=result.returncode)
                else:
                    data=json.loads(result.stdout)
                    row[width]=dict(width=data['launch_candidates'],endpoints_sha256=hashlib.sha256(ep.read_bytes()).hexdigest(),
                                    errors=data['comparison'],timing=data['timing'],runtime_s=data['runtime_seconds'],
                                    process_with_export_s=elapsed)
                args.output.write_text(json.dumps(rows,indent=2)+'\n')
                print(design,width,flush=True)


if __name__=='__main__':
    main()
