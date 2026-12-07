"""Run setup/hold timing and optionally export an adjoint or evaluate a perturbation."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np




def changes(pairs):
    result = {}
    for index, value in pairs:
        i = int(index)
        result[i] = result.get(i, 0.) + float(value)
    return result


def main():
    command = sys.argv[1:2]
    if command in (['-h'], ['--help'], []):
        print("DSTA independent post-CTS timing analysis\n"
              "  python -m dsta design DESIGN_DIR [--scene TC] [--workers 4] [--gradients FILE]\n"
              "  python -m dsta design --help\n\n"
              "Legacy native snapshot analysis\n"
              "  python -m dsta snapshot --help")
        return
    if command == ['design'] or (command and any((Path(command[0])/name).is_file() for name in ('design.json','benchmark.json'))):
        args = sys.argv[2:] if command==['design'] else sys.argv[1:]
        from .native_design import try_main
        if try_main(args): return
        from .design_cli import main as design_main
        return design_main(sys.argv[2:] if command == ['design'] else sys.argv[1:])
    parser = argparse.ArgumentParser(description=__doc__,
        epilog="For independent parallel STA from DEF, Liberty and SDC, use: python -m dsta design --help")
    parser.add_argument('snapshot')
    parser.add_argument('--scene', required=True)
    parser.add_argument('--period-ps', type=float, help='override the scene clock period used for gradient smoothing (ps)')
    parser.add_argument('--liberty', nargs='+', required=True, metavar='FILE')
    parser.add_argument('--check', choices=('setup', 'hold', 'both'), default='both')
    parser.add_argument('--load', nargs=2, action='append', default=[], metavar=('DRIVER_PIN', 'DELTA_FF'))
    parser.add_argument('--edge-delay', nargs=2, action='append', default=[], metavar=('RF_EDGE', 'DELTA_PS'))
    parser.add_argument('--gradients', metavar='FILE.npz', help='save anchor sensitivities and endpoint arrays')
    parser.add_argument('--objective', choices=('wns', 'tns'), default='wns')
    parser.add_argument('--adjoint', choices=('native', 'graph'), default='native', help='C++ replay adjoint or PyTorch LUTs and NumPy graph adjoint')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu', help='device for batched LUT partials')
    args = parser.parse_args(sys.argv[2:] if command == ['snapshot'] else sys.argv[1:])
    try:
        loads, delays = changes(args.load), changes(args.edge_delay)
        from .analysis import TimingScene
        model = TimingScene(args.snapshot, args.scene, args.liberty)
        results, output = {}, {}
        for check in ('setup', 'hold') if args.check == 'both' else (args.check,):
            results[check], arrays = model.analyze(check, args.period_ps, objective=args.objective,
                loads=loads, delays=delays, gradients=bool(args.gradients), adjoint=args.adjoint, device=args.device)
            if args.gradients:
                output.update({f'{check}_{k}': v for k, v in arrays.items()})
        if args.gradients:
            with open(args.gradients, 'wb') as stream:
                np.savez_compressed(stream, **output)
    except (ValueError, OSError, ImportError) as error:
        parser.exit(1, f'dsta: {error}\n')
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
