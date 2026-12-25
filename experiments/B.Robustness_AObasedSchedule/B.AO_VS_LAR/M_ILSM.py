"""Modified integer L-shaped method for the B2 AO-based SAA model.

Adapted from the supplied M_ILSM source: E1 (scenario retention), E2
(Top-K subgradient cuts), E3 (exact recursive recourse), the aggregate
integer optimality cut, warm start and optional root strengthening.
All internal times and costs are scaled by UNIT as in the original B2 SAA.
"""
import math
import time

import gurobipy as gp
from gurobipy import GRB
import numpy as np

from common import (N, CASES, BITS, GAP, STEP, UNIT, T, TICKS, W_LIMIT, ALPHA,
                    BETA, GAMMA, THETA, RESULTS, SCHEDULE_FIELDS, key,
                    load_case, write_csv)
from evaluate import verify_ao

# Algorithm settings from the supplied M-ILSM source.
S_RETAINED = 200
K = 50
epsilon = 1e-3
WARM_LOCAL_PASSES = 5
ROOT_ACCELERATION = True
ROOT_ORDINARY_ROUNDS = 3
ROOT_MAX_ROUNDS = 6
ROOT_LAG_TOP_K = 100
ROOT_LAG_SECONDS = 0.5
ROOT_BUDGET_SECONDS = 180
ROOT_TOL = 1e-5

# Preserve B2's exact-solve policy (zero MIP gap, no overall time limit).
# Strict threshold margin in B2's stored 24-minute units.
ETA = 5e-7
CUT_TOL = 1e-8
D_HAT = np.asarray(BITS, dtype=float) * STEP / UNIT
LIMIT, HORIZON = W_LIMIT / UNIT, T / UNIT


def configure_model(m, *, lp=False):
    m.Params.OutputFlag = 0
    m.Params.Threads = 1
    m.Params.FeasibilityTol = 1e-9
    m.Params.OptimalityTol = 1e-9
    if not lp:
        m.Params.MIPGap = GAP
        m.Params.MIPGapAbs = 0.0
        m.Params.IntFeasTol = 1e-9
        m.Params.IntegralityFocus = 1


def select_strongly_violated(q_lp, z_i, K=K, epsilon=epsilon):
    """Source's Top-K rule: relative LP violation (Q_LP-z_i)/Q_LP."""
    q_lp = np.asarray(q_lp, dtype=float)
    z_i = np.asarray(z_i, dtype=float)
    if q_lp.ndim != 1 or q_lp.shape != z_i.shape:
        raise ValueError("LP costs and estimates must have matching 1-D shapes")
    if not np.isfinite(q_lp).all() or not np.isfinite(z_i).all() or K < 0 or epsilon < 0:
        raise ValueError("Invalid Top-K cut inputs")
    relative = np.zeros_like(q_lp, dtype=float)
    positive = q_lp > 0
    np.divide(q_lp - z_i, q_lp, out=relative, where=positive)
    eligible = np.flatnonzero(positive & (q_lp > z_i) & (relative >= epsilon))
    return eligible[np.argsort(-relative[eligible], kind="stable")[:K]]


class AOData:
    """Shared scenario data, threshold margins, bounds and exact E3 recursion."""

    def __init__(self, samples):
        u, ksi, show = (np.asarray(a, dtype=float) for a in samples)
        if (u.ndim != 2 or u.shape[1] != N or not len(u) or
                ksi.shape != u.shape or show.shape != u.shape or
                not all(np.isfinite(a).all() for a in (u, ksi, show)) or
                not np.isin(show, [0, 1]).all() or np.any(ksi < 0) or
                np.any((ksi == 0) != (show == 0))):
            raise ValueError("Invalid B2 scenario arrays")
        self.u, self.ksi, self.show = u, ksi, show.astype(bool)
        self.size = len(u)
        self.U = np.rint(u * TICKS).astype(np.int64)
        self.A = np.rint(ksi * TICKS).astype(np.int64)
        # Use the same rounding and exact comparisons as evaluate.py.
        self.u = self.U / TICKS
        self.ksi = self.A / TICKS
        self.early = np.maximum(-self.u, 0.0)
        self.v_max = np.zeros_like(u)
        self.idle_max = np.zeros_like(u)
        self.v_max[:, 0] = self.early[:, 0]
        self.idle_max[:, 0] = np.maximum(self.u[:, 0], 0)
        for k in range(1, N):
            shift = self.u[:, k-1] - self.u[:, k]
            self.v_max[:, k] = np.maximum(
                self.v_max[:, k-1] + self.ksi[:, k-1] + shift - STEP / UNIT, 0)
            self.idle_max[:, k] = np.maximum(sum(BITS) * STEP / UNIT - shift, 0)
        self.eta = self.boundary_margins()

    def boundary_margins(self):
        """As in source M-ILSM, audit reachable states on the discrete grid.

        Keep the original B2 ETA except where it would exclude a valid
        non-diverted state; then shrink it. If reliable separation is not
        possible, stop instead of returning a spurious exact optimum.
        """
        grid = np.arange(1, sum(BITS)+1, dtype=np.int64) * (STEP*TICKS//UNIT)
        limit = W_LIMIT*TICKS//UNIT
        eta = np.full((self.size, N), ETA)
        for i in range(self.size):
            states = np.array([max(-self.U[i, 0], 0)], dtype=np.int64)
            for k in range(N):
                h = limit + max(-self.U[i, k], 0)
                if self.show[i, k]:
                    below = states[states < h]
                    if len(below):
                        eta[i, k] = min(ETA, float(h-below.max()) / (2*TICKS))
                        if eta[i, k] < 1e-8:
                            raise ValueError(f"Scenario {i+1}, patient {k+1}: "
                                             "threshold separation below solver tolerance")
                if k+1 < N:
                    active_service = self.A[i, k] * (states < h)
                    new = states + active_service + self.U[i, k] - self.U[i, k+1]
                    states = np.unique(np.maximum(new[:, None] - grid[None, :], 0))
        return eta

    def evaluate(self, steps, details=False):
        """E3: vectorized, exact integer-tick AO subproblem evaluation.

        steps contains appointment intervals in multiples of STEP.
        Returns per-scenario costs in the master problem's scaled units.
        """
        steps = np.asarray(steps, dtype=np.int64)
        U, A, show = self.U, self.A, self.show
        intervals = steps * (STEP*TICKS//UNIT)
        V = np.zeros_like(U)
        I = np.zeros_like(U)
        W = np.zeros_like(U)
        D = np.zeros_like(show)
        V[:, 0] = np.maximum(-U[:, 0], 0)
        I[:, 0] = np.maximum(U[:, 0], 0)
        for k in range(1, N):
            v = V[:, k-1] + A[:, k-1]*(~D[:, k-1]) + U[:, k-1] - U[:, k] - intervals[k-1]
            V[:, k] = np.maximum(v, 0)
            I[:, k] = np.maximum(-v, 0)
            wait = np.maximum(V[:, k] - np.maximum(-U[:, k], 0), 0)
            D[:, k] = show[:, k] & (wait >= W_LIMIT*TICKS//UNIT)
            W[:, k] = np.where(show[:, k], np.minimum(wait, W_LIMIT*TICKS//UNIT), 0)
        O = np.maximum(V[:, -1] + A[:, -1]*(~D[:, -1]) + U[:, -1]
                       + intervals.sum() - T*TICKS//UNIT, 0)
        q = np.sum(BETA*I/TICKS + ALPHA*W/TICKS + (THETA/UNIT)*D, axis=1) + GAMMA*O/TICKS
        if details:
            return q, V/TICKS, I/TICKS, W/TICKS, D, O/TICKS
        return q


def appointment_variables(m):
    """Identical B2 schedule set: 1..7 steps, x_1 <= x_k."""
    y = m.addVars(N-1, len(BITS), vtype=GRB.BINARY, name="y")
    slots = [gp.quicksum(w*y[k, p] for p, w in enumerate(BITS)) for k in range(N-1)]
    m.addConstr(slots[0] >= 1)
    m.addConstrs(slots[k] >= slots[0] for k in range(1, N-1))
    x = [(STEP/UNIT)*v for v in slots]
    return y, x


def decode(values):
    """The three bits are ordered (4,2,1), matching common.py."""
    return np.asarray(values, dtype=int).reshape(N-1, len(BITS)) @ np.asarray(BITS)


def add_scenario(m, data, i, x, *, relax=False):
    """One AO recourse block, shared by ranking, master, LP and root MILPs.

    For a fixed-x LP the returned recurrence and overtime constraints carry
    the RHS that depends on x. Their duals give the subgradient n-b.
    This is the original B2 SAA reformulation with bounded binary relaxation.
    """
    u, ksi, show = data.u[i], data.ksi[i], data.show[i]
    v_max, idle_max, early, eta = data.v_max[i], data.idle_max[i], data.early[i], data.eta[i]
    suffix = str(i)
    kind = GRB.CONTINUOUS if relax else GRB.BINARY
    V = m.addVars(N, name="V_"+suffix)
    I = m.addVars(N, name="I_"+suffix)
    W = m.addVars(N, ub=LIMIT, name="W_"+suffix)
    div = m.addVars(N, ub=1, vtype=kind, name="div_"+suffix)
    busy = m.addVars(N, ub=1, vtype=kind, name="busy_"+suffix)
    O = m.addVar(name="O_"+suffix)
    V[0].LB = V[0].UB = float(v_max[0])
    I[0].LB = I[0].UB = float(idle_max[0])
    busy[0].UB = W[0].UB = div[0].UB = 0.0
    rec = []
    for k in range(1, N):
        rec.append(m.addConstr(V[k] - I[k] - V[k-1] + float(ksi[k-1])*div[k-1]
                               == float(ksi[k-1] + u[k-1] - u[k]) - x[k-1]))
        m.addConstr(V[k] <= float(v_max[k])*busy[k])
        m.addConstr(I[k] <= float(idle_max[k])*(1-busy[k]))
        if show[k]:
            h = LIMIT + float(early[k])
            excess = max(0.0, float(v_max[k])-h)
            m.addConstr(V[k] >= h*div[k])
            m.addConstr(V[k] <= h-float(eta[k]) + max(0.0, float(v_max[k])-h+float(eta[k]))*div[k])
            m.addConstr(W[k] >= V[k] - float(early[k]) - excess*div[k])
            m.addConstr(W[k] >= LIMIT*div[k])
        else:
            W[k].UB = div[k].UB = 0.0
    overtime = m.addConstr(O - V[N-1] + float(ksi[-1])*div[N-1]
                           >= float(ksi[-1]+u[-1]-HORIZON) + sum(x))
    obj = BETA*I.sum() + GAMMA*O + gp.quicksum(
        ALPHA*W[k] + (THETA/UNIT)*div[k] for k in range(N) if show[k])
    return obj, rec, overtime, (V, I, W, div, busy, O)


def scenario_mip(data, i, gradient=None, seconds=None):
    """Single-scenario minimization or Lagrangian bound at a root node."""
    m = gp.Model("AO_scenario")
    try:
        configure_model(m)
        y, x = appointment_variables(m)
        obj, _, _, _ = add_scenario(m, data, i, x)
        if gradient is not None:
            obj -= gp.quicksum(float(g)*v for g, v in zip(gradient, x))
        if seconds is not None:
            m.Params.TimeLimit = seconds
        m.setObjective(obj, GRB.MINIMIZE)
        m.optimize()
        if gradient is not None:
            if m.Status not in (GRB.OPTIMAL, GRB.TIME_LIMIT):
                return None
            bound = float(m.ObjBound)
            return bound if math.isfinite(bound) and abs(bound) < 1e100 else None
        if m.Status != GRB.OPTIMAL or not m.SolCount:
            raise RuntimeError(f"Scenario {i+1} ranking incomplete (status {m.Status})")
        steps = decode([round(v.X) for v in y.values()])
        value = float(m.ObjVal)
        bound = float(m.ObjBound)
        return steps, value, bound
    finally:
        m.dispose()


def select_scenarios(data, retained):
    """E1: original importance metric = row sum + column sum of cross-costs."""
    size = data.size
    opp_cost = np.zeros((size, size))
    scenario_steps = np.zeros((size, N-1), dtype=int)
    bounds = np.zeros(size)
    cache = {}
    for i in range(size):
        steps, value, bound = scenario_mip(data, i)
        schedule = tuple(steps)
        if schedule not in cache:
            cache[schedule] = data.evaluate(steps)
        q = cache[schedule]
        if not math.isclose(float(q[i]), value, rel_tol=1e-7, abs_tol=1e-7):
            raise ArithmeticError(f"Scenario {i+1}: MILP and AO evaluation disagree")
        # A very small downward guard protects the lower bound from solver roundoff.
        bounds[i] = max(0.0, min(bound, float(q[i])) - 1e-9)
        scenario_steps[i] = steps
        opp_cost[i] = q
        if (i+1) % 100 == 0 or i+1 == size:
            print(f"  Scenario ranking: {i+1}/{size}", flush=True)
    order = np.argsort(-(opp_cost.sum(axis=1) + opp_cost.sum(axis=0)), kind="stable")
    initial = scenario_steps[np.argmin(opp_cost.mean(axis=1))]
    return order[:retained], order[retained:], bounds, initial


def warm_start_steps(data, initial):
    """Reuse E1 scenario solutions, then improve by deterministic coordinate search."""
    candidates = [initial] + [np.full(N-1, j, dtype=int) for j in range(1, sum(BITS)+1)]
    cache = {}

    def score(a):
        k = tuple(a)
        if k not in cache:
            cache[k] = float(data.evaluate(a).mean())
        return cache[k]

    best = min(candidates, key=score).copy()
    value = score(best)
    for _ in range(WARM_LOCAL_PASSES):
        improved = False
        for k in range(N-1):
            trial_best = best.copy()
            for j in range(1, sum(BITS)+1):
                trial = best.copy()
                trial[k] = j
                if trial[0] > trial.min():
                    continue
                q = score(trial)
                if q < value - 1e-10:
                    trial_best, value, improved = trial, q, True
            best = trial_best
        if not improved:
            break
    return best


class LPSubproblem:
    """Reusable LP relaxation; only the RHS varies with the candidate x."""

    def __init__(self, data, i):
        self.model = gp.Model("AO_LP")
        try:
            configure_model(self.model, lp=True)
            self.model.Params.Method = 1  # dual simplex, warm reoptimization
            obj, self.rec, self.ot, _ = add_scenario(self.model, data, i, [0.0]*(N-1), relax=True)
            self.model.setObjective(obj, GRB.MINIMIZE)
            self.base = data.ksi[i, :-1] + data.u[i, :-1] - data.u[i, 1:]
            self.ot_base = float(data.ksi[i, -1]+data.u[i, -1]-HORIZON)
            self.model.update()
        except BaseException:
            self.model.dispose()
            raise

    def evaluate(self, x):
        for k, c in enumerate(self.rec):
            c.RHS = float(self.base[k] - x[k])
        self.ot.RHS = self.ot_base + float(np.sum(x))
        self.model.optimize()
        if self.model.Status != GRB.OPTIMAL:
            raise RuntimeError(f"AO LP subproblem failed (status {self.model.Status})")
        return (float(self.model.ObjVal),
                float(self.ot.Pi) - np.asarray([c.Pi for c in self.rec]))

    def dispose(self):
        self.model.dispose()


def solve(samples, *, retained=S_RETAINED, root_acceleration=ROOT_ACCELERATION):
    """Solve the same AO SAA to optimality; return B2's (minutes, cost)."""
    start = time.perf_counter()
    data = AOData(samples)
    size = data.size
    if not 1 <= retained < size:
        raise ValueError("M-ILSM requires 1 <= retained < number of scenarios")
    mp_idx, sp_idx, bounds, initial = select_scenarios(data, retained)
    if len(mp_idx) + len(sp_idx) != size or len(set(mp_idx) | set(sp_idx)) != size:
        raise ArithmeticError("Scenario partition is invalid")
    Ls = bounds[sp_idx]
    L = float(Ls.sum()/size)
    initial = warm_start_steps(data, initial)

    master = None
    lps = []
    errors = []
    lp_seen = set()
    q_cache = {}
    cut_counts = np.zeros(3, dtype=int)  # scenario-specific, aggregate, integer
    root_counts = np.zeros(2, dtype=int)
    root_bounds = []
    root_seconds = 0.0
    try:
        for i in sp_idx:
            lps.append(LPSubproblem(data, int(i)))
        master = gp.Model("B2_AO_M_ILSM")
        configure_model(master)
        master.Params.Threads = 0  # preserve original B2 AO automatic thread choice
        master.Params.LazyConstraints = 1
        master.Params.PreCrush = 1
        y, x = appointment_variables(master)
        y_list = list(y.values())
        z = master.addVar(lb=L, name="z")
        zs = master.addVars(len(sp_idx), name="zs")
        retained_cost = gp.LinExpr()
        retained_blocks = []
        for i in mp_idx:
            obj, _, _, variables = add_scenario(master, data, int(i), x)
            retained_cost += obj
            retained_blocks.append(variables)
        for j, i in enumerate(sp_idx):
            master.addConstr(zs[j] >= float(Ls[j]))
            master.addConstr(zs[j] >= GAMMA*(sum(x) + float(data.u[i, -1]) - HORIZON))
        # Retained and non-retained scenarios each contribute weight 1 / size.
        master.addConstr(z >= zs.sum()/size)
        master.setObjective(retained_cost/size + z, GRB.MINIMIZE)

        q, vv, ii, ww, dd, oo = data.evaluate(initial, details=True)
        for k in range(N-1):
            for p, bit in enumerate(BITS):
                y[k, p].Start = float(bool(int(initial[k]) & bit))
        for j, i in enumerate(mp_idx):
            V, I, W, div, busy, O = retained_blocks[j]
            for k in range(N):
                V[k].Start, I[k].Start = float(vv[i, k]), float(ii[i, k])
                W[k].Start, div[k].Start = float(ww[i, k]), float(dd[i, k])
                busy[k].Start = float(k > 0 and vv[i, k] > 0)
            O.Start = float(oo[i])
        for j, i in enumerate(sp_idx):
            zs[j].Start = float(max(q[i], Ls[j]))
        z.Start = float(np.maximum(q[sp_idx], Ls).sum()/size)

        def evaluate_lp(x0):
            values = np.zeros(len(lps))
            grads = np.zeros((len(lps), N-1))
            for j, lp in enumerate(lps):
                values[j], grads[j] = lp.evaluate(x0)
            return values, grads

        def subgradient(q0, grad, x0):
            return float(q0) + gp.quicksum(float(g)*(v-float(a))
                                           for g, v, a in zip(grad, x, x0))

        def add_integer_cut(model, bits, q_nonretained):
            if q_nonretained < L - 1e-7:
                raise ArithmeticError("AO recourse cost below scenario lower bound")
            # Standard aggregate integer optimality cut; same = 1-Hamming distance.
            same = gp.LinExpr([1 if b else -1 for b in bits], y_list) + 1 - sum(bits)
            model.cbLazy(z >= L + max(0.0, q_nonretained-L)*same)
            cut_counts[2] += 1

        def callback(model, where):
            nonlocal root_seconds
            try:
                if where == GRB.Callback.MIPSOL:
                    bits = tuple(round(v) for v in model.cbGetSolution(y_list))
                    steps = decode(bits)
                    x0 = steps * STEP / UNIT
                    current_z = model.cbGetSolution(z)
                    if bits not in lp_seen:
                        lp_seen.add(bits)
                        lp_q, grads = evaluate_lp(x0)
                        current_zs = np.asarray([model.cbGetSolution(zs[j]) for j in range(len(sp_idx))])
                        # E2: individual Top-K strongly violated cuts.
                        for j in select_strongly_violated(lp_q, current_zs):
                            j = int(j)
                            model.cbLazy(zs[j] >= subgradient(lp_q[j], grads[j], x0))
                            cut_counts[0] += 1
                        # The source's aggregate subgradient cut.
                        avg_lp = float(lp_q.sum()/size)
                        if current_z < avg_lp - ROOT_TOL:
                            model.cbLazy(z >= subgradient(avg_lp, grads.sum(axis=0)/size, x0))
                            cut_counts[1] += 1
                            return
                    # E3: physical recursion on all omitted scenarios, no integer sub-MILPs.
                    if bits not in q_cache:
                        q_cache[bits] = float(data.evaluate(steps)[sp_idx].sum()/size)
                    if current_z < q_cache[bits] - CUT_TOL:
                        add_integer_cut(model, bits, q_cache[bits])

                elif where == GRB.Callback.MIPNODE and root_acceleration:
                    if (model.cbGet(GRB.Callback.MIPNODE_NODCNT) != 0 or
                            model.cbGet(GRB.Callback.MIPNODE_STATUS) != GRB.OPTIMAL or
                            len(root_bounds) >= ROOT_MAX_ROUNDS or root_seconds >= ROOT_BUDGET_SECONDS):
                        return
                    begun = time.perf_counter()
                    root_bounds.append(model.cbGet(GRB.Callback.MIPNODE_OBJBND))
                    root_y = np.asarray(model.cbGetNodeRel(y_list)).reshape(N-1, len(BITS))
                    root_x = root_y @ D_HAT
                    current_zs = np.asarray([model.cbGetNodeRel(zs[j]) for j in range(len(sp_idx))])
                    lp_q, grads = evaluate_lp(root_x)
                    violations = lp_q - current_zs
                    for j in np.flatnonzero(violations > ROOT_TOL):
                        j = int(j)
                        model.cbLazy(zs[j] >= subgradient(lp_q[j], grads[j], root_x))
                        root_counts[0] += 1
                    # Source's Lagrangian strengthening of the ordinary LP cuts.
                    if (len(root_bounds) >= ROOT_ORDINARY_ROUNDS or
                            (len(root_bounds) >= 2 and root_bounds[-1] <= root_bounds[-2]+ROOT_TOL)):
                        for j in np.argsort(-violations, kind="stable")[:ROOT_LAG_TOP_K]:
                            remaining = ROOT_BUDGET_SECONDS-root_seconds-(time.perf_counter()-begun)
                            if remaining <= 0.01:
                                break
                            j = int(j)
                            grad = grads[j]
                            bound = scenario_mip(data, int(sp_idx[j]), grad,
                                                 min(ROOT_LAG_SECONDS, remaining))
                            if bound is None:
                                continue
                            linear = float(grad @ root_x)
                            if (bound > float(lp_q[j])-linear+ROOT_TOL and
                                    bound+linear > current_zs[j]+ROOT_TOL):
                                model.cbLazy(zs[j] >= bound + gp.quicksum(float(g)*v for g, v in zip(grad, x)))
                                root_counts[1] += 1
                    root_seconds += time.perf_counter()-begun
            except Exception as exc:
                errors.append(exc)
                model.terminate()

        preprocessing = time.perf_counter()-start
        master.optimize(callback)
        if errors:
            raise RuntimeError("AO M-ILSM callback failed") from errors[0]
        if master.Status != GRB.OPTIMAL or not master.SolCount:
            raise RuntimeError(f"AO M-ILSM incomplete (status {master.Status}, solutions {master.SolCount})")
        steps = decode([round(v.X) for v in y_list])
        schedule = [int(v)*STEP for v in steps]
        value = float(data.evaluate(steps).mean()*UNIT)
        # Check both the full physical recursion and the independent B2 evaluator.
        if not math.isclose(value, float(master.ObjVal)*UNIT, rel_tol=1e-8, abs_tol=1e-6):
            raise ArithmeticError(f"AO M-ILSM objective mismatch: {value} vs {master.ObjVal*UNIT}")
        verify_ao(samples, schedule, value)
        print(f"  AO optimal cost = {value:.8f}, preprocessing = {preprocessing:.2f}s, "
              f"total = {time.perf_counter()-start:.2f}s; "
              f"MIPSOL cuts = {cut_counts.tolist()}, root cuts = {root_counts.tolist()}", flush=True)
        return schedule, value
    finally:
        if master is not None:
            master.dispose()
        for lp in lps:
            lp.dispose()


def run(directory=RESULTS):
    def records():
        for i, case in enumerate(CASES, 1):
            print(f"AO M-ILSM {i}/{len(CASES)}  {key(case)}", flush=True)
            schedule, value = solve(load_case(i))
            yield key(case) + [schedule, value]
    write_csv(directory, "AO.csv", SCHEDULE_FIELDS, records())


if __name__ == "__main__":
    run()
