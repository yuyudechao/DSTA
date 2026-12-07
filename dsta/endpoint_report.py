"""Read default STA endpoint reports and compare the worst slack per edge."""
import csv
import hashlib
import math


def digest(path):
    with path.open('rb') as stream:
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b''):
            sha.update(block)
        return sha.hexdigest()


def read_slacks(path, metadata=None):
    values = {'setup': {}, 'hold': {}}
    with path.open() as stream:
        if metadata is not None and stream.readline().rstrip().split('\t') != metadata:
            raise ValueError(f"Reference fingerprint mismatch in {path}")
        reader = csv.reader(stream, delimiter='\t', quoting=csv.QUOTE_NONE)
        if next(reader) != ['check', 'endpoint', 'rf', 'slack_ps']:
            raise ValueError(f"Invalid endpoint table {path}")
        for kind, pin, rf, value in reader:
            key = (pin, int(rf))
            rows = values[kind]
            slack = float(value)
            if not math.isfinite(slack):
                raise ValueError(f'Nonfinite slack for {pin} in {path}')
            rows[key] = min(rows.get(key, float('inf')), slack)
    return values


def compare(predicted, reference, meta):
    import numpy as np
    timed, ref = read_slacks(predicted), read_slacks(reference, meta)
    result = {}
    for kind in ref:
        a, b = timed[kind], ref[kind]
        keys = a.keys() & b.keys()
        errors = np.fromiter((abs(a[k]-b[k]) for k in keys), dtype=float, count=len(keys))
        if not len(errors) or not np.isfinite(errors).all():
            raise ValueError(f"Missing or nonfinite {kind} results")
        worst = max(keys, key=lambda k: abs(a[k]-b[k]))
        result[kind] = dict(compared=len(keys), rf_samples=len(keys), p95_ps=float(np.quantile(errors, .95)), p99_ps=float(np.quantile(errors,.99)),
                            reference_only=len(b.keys()-a.keys()),
                            dsta_only=len(a.keys()-b.keys()), mae_ps=float(errors.mean()),
                            max_ps=float(errors.max()), worst_pin=worst[0], worst_rf=worst[1],
                            worst_dsta_ps=a[worst], worst_reference_ps=b[worst])
    return result
