# -*- coding: utf-8 -*-
"""Section 6.3: direct SAA (deterministic-equivalent MILP).
Run this file independently in PyCharm. No M-ILSM, scenario selection or cuts.
Uses the existing data/u.npy, data/ksi.npy, data/b.npy (24-minute units).
"""
import json
import math
from pathlib import Path

import gurobipy as gp
from gurobipy import GRB
import numpy as np
from utils import save_schedule

# -------------------- Fixed experimental parameters --------------------
S = 1000
N = 10
alpha = 0.1
beta = 1.0
gamma = 1.5
unit = 24
D = 6
decode = 2 ** np.arange(3)[::-1]  # [4,2,1]
trans = unit / D
P = int(decode.sum())
BITS = len(decode)
D_hat = decode / trans
T = 240 / unit
ETA = 1e-5
ROUND_OFF = 1e-12
W_minutes = float("inf")
theta_original = 75
method = 'SAA_Fig2d_NWTL'
TimeLimit = GRB.INFINITY  # same as the Section 6.3 source scripts
MIPGap = 0.0  # Solve to optimality
MIPGapAbs = 0.0

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data'


def load_data():
    """Use the same original sample for every WTL; never regenerate it here."""
    config_path = DATA_DIR / 'data_config.json'
    config = json.loads(config_path.read_text(encoding='utf-8')) if config_path.exists() else {}
    if 'raw_unit_minutes' in config and config['raw_unit_minutes'] != unit:
        raise ValueError('Data time unit does not match unit=24.')
    raw = {}
    for name in ('u', 'ksi', 'b'):
        path = DATA_DIR / (name + '.npy')
        if not path.is_file():
            raise FileNotFoundError('Missing shared sample: ' + str(path))
        raw[name] = np.load(path, allow_pickle=False)[:S, :N]
    if any(a.shape != (S, N) or not np.isfinite(a).all() for a in raw.values()):
        raise ValueError('Invalid sample dimensions or nonfinite values.')
    if not np.isin(raw['b'], [0, 1]).all() or np.any(raw['ksi'] < 0):
        raise ValueError('Invalid show-up indicators or service durations.')
    no_show = raw['b'] == 0
    if np.any(raw['ksi'][no_show] != 0) or not np.allclose(
            raw['u'][no_show], float(format(10 / unit, '.4g')), rtol=0, atol=1e-12):
        raise ValueError('No-show patients must have zero service and ghost arrival at the grace limit.')
    return raw, config


def compute_bounds(u, ksi):
    """Valid scenario-specific upper bounds for V and I.
    V is largest when no service is skipped and every interval is minimal.
    I <= max(0, xmax + u_k - u_(k-1)), since V and service are nonnegative.
    Bounds for the first patient are fixed directly (no negative index).
    """
    max_V = np.zeros_like(u, dtype=float)
    max_I = np.zeros_like(u, dtype=float)
    max_V[:, 0] = np.maximum(-u[:, 0], 0)
    max_I[:, 0] = np.maximum(u[:, 0], 0)
    for k in range(1, N):
        max_V[:, k] = np.maximum(max_V[:, k-1] + ksi[:, k-1]
                                 + u[:, k-1] - u[:, k] - 1 / trans, 0)
        max_I[:, k] = np.maximum(P / trans + u[:, k] - u[:, k-1], 0)
    # Tiny outward padding protects against floating-point roundoff.
    return max_V + ROUND_OFF, max_I + ROUND_OFF


def run():
    raw, config = load_data()
    u, ksi, b_show = (raw[name] for name in ('u', 'ksi', 'b'))
    row = dict(method=method, S=S, N=N, W_bar_minutes=W_minutes, theta=theta_original)
    MIP = None
    try:
        theta = theta_original / unit
        W_bar = W_minutes / unit
        no_limit = math.isinf(W_minutes)
        wait_max_V, wait_max_I = compute_bounds(u, ksi)

        # -------------------- Direct deterministic equivalent --------------------
        MIP = gp.Model(method)
        MIP.Params.OutputFlag = 1
        MIP.Params.LogToConsole = 1
        MIP.Params.LogFile = ""  # console only; do not save a solver log
        MIP.Params.FeasibilityTol = 1e-9
        MIP.Params.IntFeasTol = 1e-9
        MIP.Params.MIPGap = MIPGap
        MIP.Params.MIPGapAbs = MIPGapAbs
        MIP.Params.TimeLimit = TimeLimit

        # First stage: one common appointment schedule for all S scenarios.
        x = MIP.addVars(N-1, BITS, vtype=GRB.BINARY, name='x')
        intervals = [gp.quicksum(float(D_hat[p]) * x[k,p] for p in range(BITS))
                     for k in range(N-1)]
        MIP.addConstrs((gp.quicksum(int(decode[p])*x[k,p] for p in range(BITS)) >= 1
                        for k in range(N-1)), name='interval_min')
        MIP.addConstrs((gp.quicksum(int(decode[p])*x[k,p] for p in range(BITS)) <= P
                        for k in range(N-1)), name='interval_max')
        MIP.addConstrs((intervals[0] <= intervals[k] for k in range(1,N-1)),
                       name='first_interval_min')
        total_interval = gp.quicksum(intervals)

        # Second stage: all 1000 scenarios are explicitly represented.
        V = MIP.addVars(S, N, lb=0, name='V')
        Y = MIP.addVars(S, N, lb=0, name='Y')
        I = MIP.addVars(S, N, lb=0, name='I')
        W = MIP.addVars(S, N, lb=0, name='W')
        t = MIP.addVars(S, N, vtype=GRB.BINARY, name='t')
        v_1 = MIP.addVars(S, N, vtype=GRB.BINARY, name='v_1')
        O = MIP.addVars(S, lb=0, name='O')

        MIP.setObjective((gp.quicksum(int(b_show[i,k]) * (alpha * W[i,k] + theta * t[i,k])
                                       + beta * I[i,k] for i in range(S) for k in range(N))
                          + gamma * gp.quicksum(O[i] for i in range(S))) / S, GRB.MINIMIZE)

        for i in range(S):
            MIP.addConstr(V[i,0] == max(-float(u[i,0]), 0), name=f'initial_V[{i}]')
            MIP.addConstr(I[i,0] == max(float(u[i,0]), 0), name=f'initial_I[{i}]')
            MIP.addConstr(W[i,0] == 0, name=f'initial_W[{i}]')
            MIP.addConstr(t[i,0] == 0, name=f'initial_t[{i}]')
            for k in range(1,N):
                MIP.addConstr(V[i,k] - I[i,k] == V[i,k-1]
                              + float(ksi[i,k-1]) * (1-t[i,k-1])
                              + float(u[i,k-1]-u[i,k]) - intervals[k-1],
                              name=f'recursion[{i},{k}]')
            for k in range(N):
                M_V = float(wait_max_V[i,k])
                M_I = float(wait_max_I[i,k])
                early = max(-float(u[i,k]), 0)
                # Complementarity of V and I (same as the original model).
                MIP.addConstr(V[i,k] <= M_V * v_1[i,k], name=f'V_bound[{i},{k}]')
                MIP.addConstr(I[i,k] <= M_I * (1-v_1[i,k]), name=f'I_bound[{i},{k}]')
                MIP.addConstr(W[i,k] >= Y[i,k] - early, name=f'waiting[{i},{k}]')
                if no_limit:
                    # NWTL: no diversion, and no waiting time truncation.
                    MIP.addConstr(t[i,k] == 0, name=f'no_diversion[{i},{k}]')
                    MIP.addConstr(Y[i,k] == V[i,k], name=f'no_truncation[{i},{k}]')
                else:
                    H = W_bar + early
                    M_eta = max(0.0, M_V - H + ETA)
                    # Y=min(V,H), with t=1 at the threshold as in the revised MILP.
                    MIP.addConstr(Y[i,k] <= H, name=f'Y_H[{i},{k}]')
                    MIP.addConstr(Y[i,k] <= V[i,k], name=f'Y_V[{i},{k}]')
                    MIP.addConstr(Y[i,k] >= H * t[i,k], name=f'Y_H_lower[{i},{k}]')
                    MIP.addConstr(Y[i,k] >= V[i,k] - M_V*t[i,k], name=f'Y_V_lower[{i},{k}]')
                    MIP.addConstr(V[i,k] <= H - ETA + M_eta*t[i,k],
                                  name=f'diversion_boundary[{i},{k}]')
            MIP.addConstr(O[i] >= V[i,N-1] + float(ksi[i,N-1]) * (1-t[i,N-1])
                          - T + total_interval + float(u[i,N-1]), name=f'overtime[{i}]')

        # -------------------- Solve directly with Gurobi --------------------
        MIP.update()
        print(f"{method}: S={S}, N={N}, W_bar=NWTL, theta={theta_original}", flush=True)
        MIP.optimize()
        return save_schedule(MIP, x, D_hat, N, unit, row)
    finally:
        if MIP is not None:
            MIP.dispose()


if __name__ == '__main__':
    run()
