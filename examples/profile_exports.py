"""Separate the optional all-endpoint TSV writer from a summary-only STA run."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from examples.profile_designs import DESIGNS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, help='track the former worst RFs in the new endpoint table')
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text()) if args.baseline else {}
    rows = {}
    with TemporaryDirectory() as directory:
        table = Path(directory) / 'endpoints.tsv'
        for name in DESIGNS:
            start = perf_counter()
            output = subprocess.check_output([sys.executable, '-m', 'dsta', 'design',
                                              'benchmarks/' + name, '--backend', 'native',
                                              '--profile', '--endpoints', str(table)])
            wall = perf_counter() - start
            metrics = json.loads(output)
            rows[name] = dict(process_s=wall, bytes=table.stat().st_size, profile=metrics['profile'])
            if name in baseline:
                wanted = {(h, e['worst_pin'], e['worst_rf']): e for h, e in baseline[name]['errors'].items()}
                matches = {}
                with table.open() as stream:
                    for check, pin, rf, slack in csv.reader(stream, delimiter='\t', quoting=csv.QUOTE_NONE):
                        if not rf.isdigit(): continue
                        entry = wanted.get((check, pin, int(rf)))
                        if entry:
                            matches[check] = dict(pin=pin, rf=int(rf), previous=entry['worst_dsta_ps'],
                                                  reference=entry['worst_reference_ps'], current=float(slack))
                if len(matches) != len(wanted): raise ValueError(f'Missing former worst endpoint in {name}')
                rows[name]['previous_worst'] = matches
            args.output.write_text(json.dumps(rows, indent=2) + '\n')


if __name__ == '__main__':
    main()
