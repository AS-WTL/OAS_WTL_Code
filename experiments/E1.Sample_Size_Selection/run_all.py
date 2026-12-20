"""SAA sample-size experiment using common random numbers (nested samples)."""
import csv
import sys
sys.dont_write_bytecode = True
from pathlib import Path

import numpy as np
from generate_data import generate_data, replication_seed, UNIT
from SAA import solve_saa
from utils import recursive_costs, summary

SIZES = (100, 250, 500, 750, 1000, 1500)
S_POOL = 2000
N = 10
W_BAR = 75
THETA = 75
M = 10
S_OUT = 10000
FIELDS = ['S', 'LB', 'CI_LB', 'UB', 'CI_UB', 'G_M']
REPLICATION_FIELDS = ['S', 'replication', 'LB', 'UB', 'Gap_percent']


def replication_samples(m):
    """One independent in-sample pool and one independent evaluation sample."""
    training = generate_data(S_POOL, N, replication_seed(S_POOL, m, 0))
    evaluation = generate_data(S_OUT, N, replication_seed(S_POOL, m, 1))
    return training, evaluation


def main():
    if max(SIZES) > S_POOL:
        raise ValueError('A sample size exceeds the in-sample pool size.')
    lower = {S: [] for S in SIZES}
    upper = {S: [] for S in SIZES}
    row = dict(W_bar_minutes=W_BAR, theta=THETA)
    replications = []

    for m in range(1, M+1):
        training, evaluation = replication_samples(m)
        for S in SIZES:
            # Nested in-sample subsets; the same out-of-sample scenarios
            # are used for each candidate schedule within this replication.
            raw = {name: values[:S] for name, values in training.items()}
            intervals, lb = solve_saa(raw, W_BAR, THETA)
            ub = float(np.mean(recursive_costs(evaluation, intervals, row, UNIT)))
            lower[S].append(lb)
            upper[S].append(ub)
            replications.append(dict(S=S, replication=m, LB=lb, UB=ub,
                                     Gap_percent=100*(ub-lb)/ub))
            print(f'S={S}, replication={m}/{M}: LB={lb:.8f}, UB={ub:.8f}',
                  flush=True)

    results = Path(__file__).resolve().parent / 'results'
    results.mkdir(parents=True, exist_ok=True)
    path = results / 'SampleSize.csv'
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for S in SIZES:
            writer.writerow(summary(S, lower[S], upper[S]))
    details_path = results / 'SampleSize_replications.csv'
    with details_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=REPLICATION_FIELDS)
        writer.writeheader()
        writer.writerows(sorted(replications, key=lambda r: (r['S'], r['replication'])))
    print(f'Saved {path} and {details_path}', flush=True)


if __name__ == '__main__':
    main()
