"""Generate common scenario files for the 13 unique Table EC.2 instances."""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import scipy
from scipy.stats import truncnorm
from experiment_config import ROOT, CASES, UNIT, DEFAULT_S, DEFAULT_N, DEFAULT_SEED


def round_sig4(arr):
    return np.array([float(format(v, '.4g')) for v in arr.ravel()]).reshape(arr.shape)


def sample_case(params, S, N, seed):
    # Reset the two original RNGs for each case: common random numbers.
    np.random.seed(seed)
    random.seed(seed)
    u = np.zeros((S, N)); ksi = np.zeros((S, N)); b = np.ones((S, N), dtype=np.int8)
    u_lb, u_ub = -30 / UNIT, params['u_upper'] / UNIT
    mu_u, sd_u = params['mu_u'] / UNIT, params['sigma_u'] / UNIT
    mu_X, sigma_X = params['mu_ksi'] / UNIT, params['sigma_ksi'] / UNIT
    sigma_ln = np.sqrt(np.log(1 + sigma_X**2 / mu_X**2))
    mu_ln = np.log(mu_X) - 0.5 * sigma_ln**2
    a, c = (u_lb-mu_u)/sd_u, (u_ub-mu_u)/sd_u
    d = (np.log(75/UNIT)-mu_ln)/sigma_ln
    # Same sampling order and distributions as the uploaded generate_data.py.
    for s in range(S):
        u[s] = truncnorm.rvs(a, c, loc=mu_u, scale=sd_u, size=N)
        ksi[s] = np.exp(truncnorm.rvs(-np.inf, d, loc=mu_ln, scale=sigma_ln, size=N))
    for k in range(N):
        for s in range(S):
            if random.random() < params['p_ns']:
                b[s,k] = 0
                u[s,k] = u_ub  # ghost arrival at this case's latest arrival time
                ksi[s,k] = 0
    return dict(u=round_sig4(u), ksi=round_sig4(ksi), b=b)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenarios', type=int, default=DEFAULT_S)
    parser.add_argument('--patients', type=int, default=DEFAULT_N)
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'data')
    args = parser.parse_args()
    if args.scenarios < 1 or args.patients < 2:
        parser.error('Require scenarios >= 1 and patients >= 2')
    root = args.output_dir.resolve()
    if root.exists() and any(root.iterdir()):
        parser.error('Output directory is not empty; choose a new directory to preserve samples.')
    root.mkdir(parents=True, exist_ok=True)
    for case, params in CASES.items():
        folder = root/case; folder.mkdir()
        arrays = sample_case(params, args.scenarios, args.patients, args.seed)
        for name, array in arrays.items():
            np.save(folder/f'{name}.npy', array)
        meta = dict(case_id=case, **params, S=args.scenarios, N=args.patients, seed=args.seed,
                    raw_unit_minutes=UNIT, significant_digits=4, u_lower=-30, ksi_lower=0, ksi_upper=75,
                    b_definition='1=show-up; 0=no-show', numpy_version=np.__version__, scipy_version=scipy.__version__)
        (folder/'data_config.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
        print(f'{case}: {args.scenarios} scenarios, {args.patients} patients')

if __name__ == '__main__':
    main()
