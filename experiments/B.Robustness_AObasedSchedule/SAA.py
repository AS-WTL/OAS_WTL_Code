"""Direct deterministic equivalent of the AO sample average approximation."""
import csv
import math

import gurobipy as gp
from gurobipy import GRB
import numpy as np

from common import (N, CASES, BITS, GAP, STEP, UNIT, T, W_LIMIT, ALPHA,
                    BETA, GAMMA, THETA, RESULTS, AO_FIELDS, key, load_case)
from evaluate import verify_ao

# Strict side of the WTL threshold in the stored 24-minute units.
ETA = 5e-7


def build_model(samples):
    u, ksi, show = samples
    size = len(u)
    limit, horizon, step = W_LIMIT / UNIT, T / UNIT, STEP / UNIT
    early = np.maximum(-u, 0.0)
    # Upper bounds from the recursion with the shortest or longest interval.
    v_max, idle_max = np.zeros_like(u), np.zeros_like(u)
    v_max[:, 0] = early[:, 0]
    idle_max[:, 0] = np.maximum(u[:, 0], 0)
    for k in range(1, N):
        shift = u[:, k-1] - u[:, k]
        v_max[:, k] = np.maximum(v_max[:, k-1] + ksi[:, k-1] + shift - step, 0)
        idle_max[:, k] = np.maximum(sum(BITS) * step - shift, 0)

    m = gp.Model("Appendix_B_AO")
    m.Params.MIPGap = GAP
    m.Params.MIPGapAbs = 0.0
    m.Params.FeasibilityTol = 1e-9
    m.Params.IntFeasTol = 1e-9
    m.Params.OptimalityTol = 1e-9
    m.Params.IntegralityFocus = 1

    bits = m.addVars(N-1, len(BITS), vtype=GRB.BINARY, name="x")
    slots = [gp.quicksum(w*bits[k, j] for j, w in enumerate(BITS)) for k in range(N-1)]
    m.addConstr(slots[0] >= 1)
    m.addConstrs(slots[k] >= slots[0] for k in range(1, N-1))
    intervals = [step*y for y in slots]  # three bits impose the upper bound 7

    V = m.addVars(size, N, name="V")
    I = m.addVars(size, N, name="I")
    W = m.addVars(size, N, ub=limit, name="W")
    t = m.addVars(size, N, vtype=GRB.BINARY, name="divert")
    busy = m.addVars(size, N, vtype=GRB.BINARY, name="busy")
    O = m.addVars(size, name="O")
    objective = gp.LinExpr()
    for s in range(size):
        for k in range(N):
            v, idle, wait, div = V[s, k], I[s, k], W[s, k], t[s, k]
            if k == 0:
                v.LB = v.UB = float(v_max[s, k])
                idle.LB = idle.UB = float(idle_max[s, k])
                busy[s, k].UB = 0
                wait.UB = div.UB = 0
            else:
                m.addConstr(v - idle == V[s, k-1] + ksi[s, k-1]*(1-t[s, k-1])
                            + u[s, k-1] - u[s, k] - intervals[k-1])
                m.addConstr(v <= v_max[s, k] * busy[s, k])
                m.addConstr(idle <= idle_max[s, k] * (1-busy[s, k]))
                if show[s, k]:
                    h = limit + early[s, k]
                    excess = max(0.0, v_max[s, k] - h)
                    # div=1 exactly when V >= h. Positive waiting cost makes
                    # W the minimum feasible value, including W=limit on diversion.
                    m.addConstr(v >= h * div)
                    m.addConstr(v <= h - ETA + (excess + ETA) * div)
                    m.addConstr(wait >= v - early[s, k] - excess * div)
                    m.addConstr(wait >= limit * div)
                else:
                    # No-show: zero duration and no patient charges.
                    wait.UB = div.UB = 0
            objective += BETA*idle
            if show[s, k]:
                objective += ALPHA*wait + (THETA/UNIT)*div
        finish = gp.quicksum(intervals) + u[s, -1] + V[s, N-1] + ksi[s, -1]*(1-t[s, N-1])
        m.addConstr(O[s] >= finish - horizon)
        objective += GAMMA*O[s]
    m.setObjective(objective / size, GRB.MINIMIZE)
    return m, bits


def solve(samples):
    m, bits = build_model(samples)
    try:
        m.optimize()
        if m.Status != GRB.OPTIMAL or m.SolCount == 0:
            raise RuntimeError(f"AO solve incomplete (status {m.Status}, solutions {m.SolCount})")
        schedule = [STEP * sum(w * round(bits[k, j].X) for j, w in enumerate(BITS))
                    for k in range(N-1)]
        value = float(m.ObjVal) * UNIT
        if not math.isfinite(value):
            raise ArithmeticError("Invalid AO objective")
        verify_ao(samples, schedule, value)
        return schedule, value
    finally:
        m.dispose()


def run():
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "AO.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(AO_FIELDS)
        f.flush()
        for i, case in enumerate(CASES, 1):
            print(f"AO {i}/{len(CASES)}  {key(case)}", flush=True)
            schedule, value = solve(load_case(i))
            writer.writerow(key(case) + [schedule, value])
            f.flush()


if __name__ == "__main__":
    run()
