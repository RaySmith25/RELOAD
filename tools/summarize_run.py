"""Summarize retained-runner output with the original primary paired bootstrap."""
import argparse
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evidence_bundle"))
from primary_bootstrap import (BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, METHODS,
                               bootstrap, paired_cases)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--resamples', type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument('--seed', type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    payload = json.loads(args.input.read_text(encoding='utf-8'))
    cases = paired_cases(payload['rows'])
    means = {
        method: {
            metric: statistics.fmean(case[method][metric] for case in cases)
            for metric in ('elapsed_s', 'target_forwards', 'strict_al')
            if all(case[method].get(metric) is not None for case in cases)
        }
        for method in METHODS
    }
    intervals = bootstrap(cases, args.resamples, args.seed)
    result = {'paired_cases': len(cases), 'means': means}
    result['free_over_reload'] = {
        'ratio_of_means': means['free180']['elapsed_s'] / means['reload_role7000']['elapsed_s'],
        'paired_ci95': intervals['free_over_reload'],
        'resamples': args.resamples,
        'seed': args.seed,
    }
    result['paired_bootstrap_95ci'] = intervals
    result['bootstrap_protocol'] = {
        'resamples': args.resamples,
        'seed': args.seed,
        'generator': 'Python random.Random',
        'case_order': 'ascending sample_index',
        'percentile': 'linear interpolation at (n - 1) * q',
    }
    result['note'] = 'Statistics from the supplied rows. Smoke runs are wiring checks, not estimates of the paper result. Check the corresponding occupancy audit before using any timing.'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
