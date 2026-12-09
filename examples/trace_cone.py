"""Walk the nominal raw-arrival winner and match its RF arc in an OpenSTA fanin dump."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def walk(trace, reference, pin, rf, clock, phase):
    ref_pins = {}
    ref_arcs = defaultdict(list)
    for line in reference.splitlines():
        a = line.split('\t')
        if a[0] == 'P':
            ref_pins[a[1], int(a[2] == 'fall')] = float(a[3])
        else:
            ref_arcs[a[1], int(a[3] == 'fall'), a[2], int(a[4] == 'fall')].append(float(a[-1]))
    pins = {}
    incoming = defaultdict(list)
    for r in trace:
        if r['clock'] != clock or r['phase'] != phase: continue
        if 'late' in r: pins[r['pin'], r['rf']] = r['late']
        if 'arc' in r and r['late_delay'] is not None: incoming[r['dst'], r['rf']].append(r)
    dst = pin, rf
    rows = []
    while dst in pins:
        inputs = [(pins[r['src'], r['from_rf']] + r['late_delay'], r) for r in incoming[dst]
                  if pins.get((r['src'], r['from_rf'])) is not None]
        if not inputs: break
        value, winner = max(inputs, key=lambda pair: pair[0])
        if abs(value - pins[dst]) > 1e-5: break
        src = winner['src'], winner['from_rf']
        rows.append(dict(src=src, dst=dst, arrival=value, reference=ref_pins[dst],
                         source_arrival=pins[src], source_reference=ref_pins[src],
                         delay=winner['late_delay'], reference_delays=ref_arcs[src + dst]))
        dst = src
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('trace', 'reference', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--pin', required=True)
    parser.add_argument('--rf', type=int, choices=(0, 1), required=True)
    parser.add_argument('--clock', required=True)
    parser.add_argument('--phase', type=int, default=0)
    args = parser.parse_args()
    rows = walk(json.loads(args.trace.read_text())['trace'], args.reference.read_text(),
                args.pin, args.rf, args.clock, args.phase)
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
