# -*- coding: utf-8 -*-
"""Appendix E.2: scenario generation. Run in PyCharm without arguments.
Use the fixed seed specified for each instance.
"""
import argparse
import csv
import json
import random
from pathlib import Path
import numpy as np
import scipy
from scipy.stats import truncnorm

ROOT = Path(__file__).resolve().parent
BASE = dict(p_ns=0.1, mu_ksi=21, sigma_ksi=12, u_upper=10, mu_u=-9, sigma_u=15)
LEVELS = {'u_upper': (10,15,20,25,30), 'mu_u': (-15,-9,-3,3,9), 'sigma_u': (5,10,15,20,25)}
CASES = {'baseline': BASE.copy()}
TABLE_COLUMNS = []
for parameter, levels in LEVELS.items():
    for value in levels:
        case = 'baseline' if value == BASE[parameter] else f'{"u_ub" if parameter == "u_upper" else parameter}_{value:g}'
        if case != 'baseline':
            CASES[case] = dict(BASE, **{parameter: value})
        TABLE_COLUMNS.append((parameter,value,case))
UNIT = 24
D = 6
T = 240
ALPHA = 0.1
BETA = 1.0
GAMMA = 1.5
DEFAULT_N = 10
DEFAULT_S = 1000


def round_sig4(arr):
    return np.array([float(format(v, '.4g')) for v in arr.ravel()]).reshape(arr.shape)


def sample_case(params, S, N, seed):
    # Reset both original RNGs to the specified case seed.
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



CASE_SEEDS = {
    'baseline': 2029,
    'u_ub_15': 2027,
    'u_ub_20': 2027,
    'u_ub_25': 2030,
    'u_ub_30': 2038,
    'mu_u_-15': 2029,
    'mu_u_-3': 2031,
    'mu_u_3': 2031,
    'mu_u_9': 2031,
    'sigma_u_5': 2028,
    'sigma_u_10': 2029,
    'sigma_u_20': 2029,
    'sigma_u_25': 2027,
}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,default=ROOT/'data')
    a=p.parse_args(); dest=a.output_dir.resolve()
    if dest.exists():p.error('Output already exists. Choose a new directory to preserve data.')
    dest.mkdir(parents=True)
    rows=[]
    for case,params in CASES.items():
        seed=CASE_SEEDS[case]
        folder=dest/case;folder.mkdir()
        arrays=sample_case(params,DEFAULT_S,DEFAULT_N,seed)
        for name,arr in arrays.items():
            np.save(folder/f'{name}.npy',arr)
        meta=dict(case_id=case,**params,S=DEFAULT_S,N=DEFAULT_N,seed=seed,
                  raw_unit_minutes=UNIT,significant_digits=4,u_lower=-30,
                  ksi_lower=0,ksi_upper=75,Wbar='inf',theta=75,alpha=ALPHA,
                  beta=BETA,gamma=GAMMA,T=T,D=D,numpy_version=np.__version__,
                  scipy_version=scipy.__version__)
        (folder/'data_config.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
        rows.append(meta)
        print(f'{case}: {DEFAULT_S} scenarios, {DEFAULT_N} patients',flush=True)
    with (dest/'instances.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (dest/'table_columns.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['parameter','value','case_id']);w.writerows(TABLE_COLUMNS)
    print('Data directory:', dest, flush=True)
if __name__=='__main__':main()
