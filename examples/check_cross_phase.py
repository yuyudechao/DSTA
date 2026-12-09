"""Force the Coral latch-to-gating path to be critical and check its WNS pullback."""
import argparse
import gzip
import json
from pathlib import Path

from dsta.native_design import NativeSession


def coordinates(result):
    gradients = result['gradients']
    return {field: dict(zip(gradients[key], gradients['setup_' + field]))
            for field, key in [('dload', 'net_names'), ('ddelay', 'edge_ids')]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', type=Path, help='result with same-edge-only CRPR')
    parser.add_argument('--trace', type=Path,
                        default=Path('docs/experiments/round2/constant-paths/coralnpu.json.gz'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with gzip.open(args.trace, 'rt') as stream:
        arcs = {r['arc'] for r in json.load(stream) if r.get('dst') == '_2583213_/A'
                and r['rf'] == 0 and r['src'].endswith('cg.en_latch$_DLATCH_N_/Q') and r['from_rf'] == 0}
    if len(arcs) != 1:
        raise ValueError('Expected one rise-to-rise latch-Q to gating-enable wire arc')
    bias = {arcs.pop(): 2600.}
    session = NativeSession('benchmarks/coralnpu')
    result = session.evaluate(edge_delays=bias, objective='wns', reverse='cpu')
    origin = result['timing']['setup']['wns_ps']
    values = coordinates(result)
    output = dict(forced_delay=bias, timing=result['timing'], values=values)
    if args.before:
        previous = json.loads(args.before.read_text())['values']
        gpu = coordinates(session.evaluate(edge_delays=bias, objective='wns', reverse='gpu'))
        samples = []
        for field, coords in values.items():
            prior = {int(k) if field == 'ddelay' else k: v for k, v in previous[field].items()}
            keys = sorted(coords.keys() | prior.keys())
            changed = sorted(keys, key=lambda k: abs(coords.get(k, 0.) - prior.get(k, 0.)), reverse=True)
            strongest = max(keys, key=lambda k: abs(coords.get(k, 0.)))
            for coordinate in dict.fromkeys([*changed[:2], strongest]):
                points = []
                step = .0002
                for delta in (-step, step):
                    delays, loads = bias.copy(), {}
                    if field == 'ddelay':
                        delays[coordinate] = delays.get(coordinate, 0.) + delta
                    else:
                        loads[coordinate] = delta
                    points.append(session.evaluate(edge_delays=delays, loads=loads)['timing']['setup']['wns_ps'])
                fd = (points[1] - points[0]) / (2 * step)
                cpu_value, gpu_value = coords.get(coordinate, 0.), gpu[field].get(coordinate, 0.)
                if max(abs(fd - cpu_value), abs(gpu_value - cpu_value)) > 1e-5:
                    raise AssertionError((field, coordinate, cpu_value, gpu_value, fd))
                samples.append(dict(axis=field, coordinate=coordinate, old=prior.get(coordinate, 0.),
                                    new=cpu_value, gpu=gpu_value, left=(origin-points[0])/step,
                                    right=(points[1]-origin)/step, fd=fd))
        output['samples'] = samples
    args.output.write_text(json.dumps(output, indent=2) + '\n')


if __name__ == '__main__':
    main()
