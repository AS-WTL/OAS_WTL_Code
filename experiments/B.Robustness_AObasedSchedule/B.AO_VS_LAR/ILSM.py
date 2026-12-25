"""Standard integer L-shaped method for real-time LAR, integer cuts only."""
from concurrent.futures import ProcessPoolExecutor
from math import isclose

import gurobipy as gp
from gurobipy import GRB
import numpy as np

from common import (N, CASES, BITS, GAP, STEP, UNIT, T, BETA, GAMMA, RESULTS,
                    SCHEDULE_FIELDS, key, load_case, write_csv)
from evaluate import cost


def lower_bounds(samples):
    """Each scenario incurs at least the initial idle time at the earliest possible arrivals."""
    earliest = np.arange(N) * STEP / UNIT + samples[0]
    return BETA * np.maximum(0.0, earliest.min(axis=1))


def build_master(samples):
    # As in stdILSM, costs and times in the master are scaled by UNIT.
    lb = lower_bounds(samples)
    m = gp.Model("B2_LAR_ILSM")
    m.Params.OutputFlag = 0
    m.Params.MIPGap = GAP
    m.Params.MIPGapAbs = 0.0
    m.Params.FeasibilityTol = 1e-9
    m.Params.IntFeasTol = 1e-9
    m.Params.OptimalityTol = 1e-9
    m.Params.LazyConstraints = 1
    m.Params.PreCrush = 1
    m.Params.Threads = 1
    y = m.addVars(N-1, len(BITS), vtype=GRB.BINARY, name="y")
    z = m.addVar(lb=0, name="z")
    zs = m.addVars(len(lb), lb=0, name="zs")
    steps = [gp.quicksum(w*y[k,p] for p,w in enumerate(BITS)) for k in range(N-1)]
    m.addConstr(steps[0] >= 1)
    m.addConstrs(steps[k] >= steps[0] for k in range(1,N-1))
    last = (STEP / UNIT)*gp.quicksum(steps)
    for i, bound in enumerate(lb):
        m.addConstr(zs[i] >= float(bound))
        m.addConstr(zs[i] >= GAMMA*(last + float(samples[0][i,-1]) - T/UNIT))
    m.addConstr(z >= zs.sum()/len(lb))
    m.setObjective(z, GRB.MINIMIZE)
    return m, list(y.values()), z, float(lb.mean())


def decode(bits):
    return [STEP*sum(w*b for w,b in zip(BITS, bits[k:k+len(BITS)]))
            for k in range(0, len(bits), len(BITS))]


def solve(samples):
    m, y, z, lower = build_master(samples)
    cache = {}
    errors = []

    def callback(model, where):
        if where != GRB.Callback.MIPSOL:
            return
        try:
            bits = tuple(round(v) for v in model.cbGetSolution(y))
            if bits not in cache:
                cache[bits] = cost(samples, decode(bits), "LAR") / UNIT
            q = cache[bits]
            if q < lower - 1e-9:
                raise ArithmeticError("LAR cost below the master lower bound")
            if model.cbGetSolution(z) < q - 1e-9:
                # 1 - Hamming distance from this binary first-stage solution.
                # At the candidate, the cut enforces z >= q. Else its RHS <= lower.
                same = gp.LinExpr([1 if b else -1 for b in bits], y) + 1 - sum(bits)
                model.cbLazy(z >= lower + (q - lower)*same)
        except Exception as exc:
            errors.append(exc)
            model.terminate()

    try:
        m.optimize(callback)
        if errors:
            raise RuntimeError("ILSM callback failed") from errors[0]
        if m.Status != GRB.OPTIMAL or m.SolCount == 0:
            raise RuntimeError(f"LAR solve incomplete (status {m.Status})")
        schedule = decode([round(v.X) for v in y])
        value = cost(samples, schedule, "LAR")
        if not isclose(value, m.ObjVal*UNIT, rel_tol=1e-8, abs_tol=1e-6):
            raise ArithmeticError("LAR objective and policy evaluation disagree")
        print(f"LAR optimal cost = {value:.8f}, runtime = {m.Runtime:.2f}s", flush=True)
        return schedule, value
    finally:
        m.dispose()


def _solve_case(i):
    return solve(load_case(i))


def run(directory=RESULTS, workers=1):
    if workers < 1:
        raise ValueError("workers must be positive")

    def records():
        # Each process uses a separate Gurobi environment. map preserves B1 order.
        ids = range(1, len(CASES)+1)
        if workers == 1:
            for i, case in enumerate(CASES, 1):
                print(f"LAR {i}/{len(CASES)}  {key(case)}", flush=True)
                schedule, value = _solve_case(i)
                yield key(case) + [schedule, value]
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for i, (schedule, value) in enumerate(pool.map(_solve_case, ids), 1):
                    print(f"LAR {i}/{len(CASES)}", flush=True)
                    yield key(CASES[i-1]) + [schedule, value]

    write_csv(directory, "LAR.csv", SCHEDULE_FIELDS, records())


if __name__ == "__main__":
    run()
