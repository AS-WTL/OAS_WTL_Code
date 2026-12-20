# -*- coding: utf-8 -*-
"""Appendix E.2 direct SAA, NWTL. No time limit, no dome constraints.
Run after generate_data.py; solve the 13 fixed case-specific seeds.
"""
import argparse
import csv
import json
from pathlib import Path

import gurobipy as gp
from gurobipy import GRB
import numpy as np
from generate_data import ROOT, CASES, DEFAULT_N, DEFAULT_S, UNIT, D, T, ALPHA, BETA, GAMMA

S, N = DEFAULT_S, DEFAULT_N
D_hat = np.arange(1, int(2*UNIT/D)+1, dtype=float)*D/UNIT


def load_data(folder):
    u = np.load(folder/'u.npy', allow_pickle=False)
    ksi = np.load(folder/'ksi.npy', allow_pickle=False)
    b = np.load(folder/'b.npy', allow_pickle=False)
    return u, ksi, b


def solve(folder, case):
    u, ksi, b = load_data(folder)
    # Disable console and file logging before starting the Gurobi environment.
    with gp.Env(empty=True) as env:
        env.setParam('OutputFlag', 0)
        env.setParam('LogToConsole', 0)
        env.setParam('LogFile', '')
        env.start()
        with gp.Model('E2_NWTL_SAA', env=env) as model:
            model.Params.OutputFlag = 0
            model.Params.LogToConsole = 0
            model.Params.LogFile = ''
            model.Params.MIPGap = 0.0
            model.Params.MIPGapAbs = 0.0
            model.Params.FeasibilityTol = 1e-9
            model.Params.IntFeasTol = 1e-9
            P = len(D_hat)
            # Original one-hot appointment intervals and first interval minimum.
            x = model.addVars(N-1,P,vtype=GRB.BINARY,name='x')
            intervals = [gp.quicksum(float(D_hat[p])*x[k,p] for p in range(P)) for k in range(N-1)]
            model.addConstrs((gp.quicksum(x[k,p] for p in range(P))==1 for k in range(N-1)),name='one_interval')
            model.addConstrs((intervals[0]<=intervals[k] for k in range(1,N-1)),name='first_interval_min')
            total = gp.quicksum(intervals)
            # NWTL: t=0 and Y=V. No big-M or second-stage binary variables needed.
            # For fixed x, V-I recurrence and I>=0 imply V>=true recursive V.
            # sum(I) telescopes to V_last + a constant; W and O are nondecreasing
            # in V. Hence minimizing the LP recourse attains the recursive cost.
            V = model.addVars(S,N,lb=0,name='V')
            I = model.addVars(S,N,lb=0,name='I')
            W = model.addVars(S,N,lb=0,name='W')
            O = model.addVars(S,lb=0,name='O')
            model.setObjective((gp.quicksum(ALPHA*int(b[i,k])*W[i,k]+BETA*I[i,k]
                                           for i in range(S) for k in range(N))
                                +GAMMA*gp.quicksum(O[i] for i in range(S)))/S,GRB.MINIMIZE)
            for i in range(S):
                model.addConstr(V[i,0]==max(-float(u[i,0]),0))
                model.addConstr(I[i,0]==max(float(u[i,0]),0))
                for k in range(1,N):
                    model.addConstr(V[i,k]-I[i,k]==V[i,k-1]+float(ksi[i,k-1]+u[i,k-1]-u[i,k])-intervals[k-1])
                for k in range(N):
                    model.addConstr(W[i,k]>=V[i,k]-max(-float(u[i,k]),0))
                model.addConstr(O[i]>=V[i,N-1]+float(ksi[i,N-1]+u[i,N-1])-T/UNIT+total)
            model.update()
            model.optimize()
            # Save only certified optimal schedules, never a nonoptimal incumbent.
            if model.Status != GRB.OPTIMAL or model.SolCount == 0:
                raise RuntimeError(f'{case}: no certified optimal schedule (status={model.Status}).')
            binary = np.rint([[x[k,p].X for p in range(P)] for k in range(N-1)])
            if not np.isin(binary, [0, 1]).all() or not np.all(binary.sum(axis=1) == 1):
                raise ValueError(f'{case}: invalid one-hot solution.')
            opt_x = binary @ D_hat
            if np.any(opt_x[0] > opt_x[1:]):
                raise ValueError(f'{case}: first interval minimum violated.')
            minutes = np.rint(opt_x * UNIT).astype(int).tolist()
            return minutes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=ROOT/'data')
    p.add_argument('--results-dir', type=Path, default=ROOT / 'results')
    a = p.parse_args()
    # One CSV for all 13 cases. A new run replaces the previous CSV.
    a.results_dir.mkdir(parents=True, exist_ok=True)
    path = a.results_dir/'comparison_results.csv'
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['case_id', 'schedule_minutes'])
        f.flush()
        for case in CASES:
            minutes = solve(a.data_dir/case, case)
            writer.writerow([case, json.dumps(minutes)])
            f.flush()
            print(f'{case}: {minutes}', flush=True)


if __name__ == '__main__':
    main()
