"""Measure isolated fresh processes and the synchronized native stages on one checkout."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
DESIGNS = ('aes', 'aes/scan', 'jpeg', 'jpeg/scan', 'nyuzi', 'coralnpu')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--references', type=Path, default=ROOT/'results')
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--stages-only', action='store_true', help='repeat only the synchronized stage profile')
    p.add_argument('--designs', nargs='+', default=DESIGNS)
    p.add_argument('--scene', default='TC')
    p.add_argument('--candidates', type=int, default=8)
    args = p.parse_args()
    if args.repeats < 1:
        p.error('repeats must be positive')
    data = {}
    for name in args.designs:
        cli = [sys.executable, '-m', 'dsta', 'design', 'benchmarks/'+name,
               '--scene',args.scene,'--candidates',str(args.candidates)]
        def measure(*extra):
            start = perf_counter()
            raw = subprocess.check_output(cli+list(extra), cwd=ROOT)
            elapsed = perf_counter()-start
            return elapsed, json.loads(raw)
        if args.stages_only:
            records = [measure('--profile')[1] for _ in range(args.repeats)]
            timing = records[0]['timing']
            assert all(record['timing'] == timing for record in records)
            data[name] = dict(timing=timing, profile=[record['profile'] for record in records])
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(data, indent=2)+'\n')
            print(name, flush=True)
            continue
        with tempfile.TemporaryDirectory(dir=ROOT/'cache') as folder:
            cold, first = measure('--cache-dir', folder)
        assert not first['technology_cache_hit']
        samples = []
        for _ in range(args.repeats):
            elapsed, warm = measure()
            assert warm['timing']==first['timing'] and warm['technology_cache_hit']
            samples.append(elapsed)
        samples_profile=[]
        for _ in range(args.repeats):
            _, profile = measure('--profile')
            assert profile['timing']==first['timing']
            samples_profile.append(profile['profile'])
        ref = args.references/name/'reference'/(args.scene+'.default.tsv')
        _, comparison = measure('--compare', str(ref.resolve()))
        assert comparison['timing']==first['timing']
        assert all(not (e['reference_only'] or e['dsta_only']) for e in comparison['comparison'].values())
        data[name] = dict(cold_s=cold,warm_s=samples,profile=samples_profile,
                          timing=first['timing'],errors=comparison['comparison'],
                          build_s=warm['build_seconds'],analysis_s=warm['propagate_and_gradient_seconds'])
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(data,indent=2)+'\n')
        print(name, samples,flush=True)


if __name__=='__main__':
    main()
