# -*- coding: utf-8 -*-
"""
Created on Sat Sep  9 19:12:31 2023

"""
import gurobipy as gp
from gurobipy import GRB
import numpy as np
import time
from utils import (prepare_run, final_result, write_row, ETA,
                   configure_model, alpha, reaches_limit, remaining_time,
                   TotalTimeLimitReached, time_limit_result, interrupted_mipsol_result)

S_set = [1500,1000,750,500]
S_RETAINED = 200  # retained scenarios when E1 is enabled
E1, E2, E3 = False, False, False
K = 50  # maximum number of scenario-specific cuts per candidate
epsilon = 1e-3  # relative violation threshold (Section 5.2)
beta = 1  # 医生空闲成本
gamma = 1.5  # 加班成本
decode = 2 ** np.arange(3)[::-1]  # [4,2,1], 6–42 minutes

unit = 24
D = 6
trans = unit / D
P = int(decode.sum())  # maximum number of 6-minute steps: 7
BITS = len(decode)     # number of binary variables per interval: 3
D_hat = decode / trans  # weights [1, 0.5, 0.25] in scaled units
T = 240/unit  # 周期长度
assert P == int(decode.sum())

# Optional accelerations; default uses the existing scenario-selection results-mzcompute-tabcompute.
WARM_START = "reuse"  # "reuse" or "off"
WARM_LOCAL_PASSES = 5
ROOT_ACCELERATION = True
ROOT_ORDINARY_ROUNDS = 3
ROOT_MAX_ROUNDS = 6
ROOT_LAG_TOP_K = 100  # set to S-S_ to try every scenario
ROOT_LAG_SECONDS = 0.5  # per Lagrangian MILP; use its valid bound
ROOT_BUDGET_SECONDS = 180  # soft budget, including root LP evaluations
ROOT_TOL = 1e-5


def select_strongly_violated(q_lp, z_i, K, epsilon):
    """Top-K scenarios by relative violation; indices are local to the subproblems."""
    q_lp = np.asarray(q_lp, dtype=float)
    z_i = np.asarray(z_i, dtype=float)
    if q_lp.ndim != 1 or q_lp.shape != z_i.shape:
        raise ValueError("LP costs and scenario estimates must have matching 1-D shapes")
    if not np.isfinite(q_lp).all() or not np.isfinite(z_i).all():
        raise ValueError("Nonfinite LP costs or scenario estimates")
    if K < 0 or epsilon < 0:
        raise ValueError("Require K >= 0 and epsilon >= 0")
    # Q_LP=0 cannot be positively violated by a nonnegative z_i.
    # Exclude nonpositive denominators (including small numerical negatives).
    relative_violation = np.zeros_like(q_lp)
    positive = q_lp > 0.0
    np.divide(q_lp - z_i, q_lp, out=relative_violation, where=positive)
    eligible = np.flatnonzero(positive & (q_lp > z_i) & (relative_violation >= epsilon))
    # Stable ordering: ties keep the local scenario order.
    order = np.argsort(-relative_violation[eligible], kind="stable")
    return eligible[order[:K]]


# Section 6.2: default instance selection for this script.
method = 'standard_ILSM'
TimeLimit = 7200
N_set = [8,10]
W_set = [60,75]
theta_set = [60, 75, 90]
SLEEP_SECONDS = 30

def boundary_margins(raw, Wbar, case_start):
    """Choose valid per-patient strict-threshold margins on the discrete grid.
    Enumerate reachable waiting states via integer arithmetic, allowing every
    interval in 1..7 independently (a superset of x1<=xk). Avoid excluding
    feasible physical schedules in the gap (H-ETA,H). Decimal input must be
    representable on the 1e-10 scaled-time grid, as in original rounded data.
    """
    scale = 10**10
    u, service = raw['u'], raw['ksi']
    U = np.rint(u*scale).astype(np.int64)
    A = np.rint(service*scale).astype(np.int64)
    w = int(round(Wbar*scale))
    if (np.max(np.abs(U/scale-u)) > 1e-12 or
        np.max(np.abs(A/scale-service)) > 1e-12 or abs(w/scale-Wbar)>1e-12):
        raise ValueError('Input precision exceeds verified decimal grid; inspect threshold margins.')
    if np.any(service < 0):
        raise ValueError('Negative service duration')
    grid = np.arange(1,P+1,dtype=np.int64)*int(round(scale/trans))
    S,N = U.shape
    eta = np.full((S,N), ETA)
    for i in range(S):
        remaining_time(case_start, TimeLimit)
        states = np.array([max(-U[i,0],0)],dtype=np.int64)
        for k in range(N):
            H = w + max(-U[i,k],0)
            below = states[states < H]
            if len(below):
                gap = (H-below.max())/scale
                eta[i,k] = min(ETA, gap/2)
                if eta[i,k] < 1e-8:
                    raise ValueError(f'Scenario {i}, patient {k}: threshold separation too small for reliable MILP tolerances.')
            if k+1 < N:
                service_k = A[i,k]*(states < H)
                new = states+service_k+U[i,k]-U[i,k+1]
                states = np.unique(np.maximum(new[:,None]-grid[None,:],0))
    return eta


def run_instance(S, N, W_minutes, theta_original):
    S_ = S_RETAINED if E1 else 0
    case_start = time.perf_counter()
    raw, row = prepare_run(method, S, N, W_minutes, theta_original, unit, D, S_master=S_ if E1 else None)
    MP = None
    SLP = []
    SP = []
    preprocess_SP = [None] * S
    preprocess_vars = [None] * S
    try:
        W_bar = W_minutes / unit
        theta = theta_original / unit
        eta_all = boundary_margins(raw, W_bar, case_start)
        eta = eta_all
        print("W_bar:", W_bar, "theta:", theta, "S:", S, "N:", N)
        print("=================Start scenario selection====================")
        u, ksi, b_show = raw['u'], raw['ksi'], raw['b']

        wait_max_V = [[0 for k in range(N)] for i in range(S)]
        wait_max_I = [[0 for k in range(N)] for i in range(S)]
        for i in range(S):
            remaining_time(case_start, TimeLimit)
            for k in range(N):
                wait_max_V[i][k] = sum(ksi[i][j] + max(u[i][j], 0) for j in range(k)) + sum(
                    max(-u[i][j], 0) for j in range(k + 1))
                wait_max_I[i][k] = max(u[i][0], 0) if k == 0 else P/trans + max(-u[i][k - 1], 0) + max(u[i][k], 0)


        def Clu_get_lb(i):
            sp = gp.Model()
            configure_model(sp)
            V = sp.addVars(N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
            Y = sp.addVars(N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
            I = sp.addVars(N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
            W = sp.addVars(N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
            t = sp.addVars(N, vtype=GRB.BINARY)
            v_1 = sp.addVars(N, vtype=GRB.BINARY)
            # v_2 = sp.addVars(N, vtype=GRB.BINARY)
            x_i = sp.addVars(N - 1, len(decode), vtype=GRB.BINARY)
            O = sp.addVar(lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)

            obj = 0
            for k in range(N):
                obj += b_show[i][k] * (alpha * W[k] + theta * t[k]) + beta * I[k]
            obj += gamma * O
            sp.setObjective(obj, sense=GRB.MINIMIZE)

            sp.addConstrs(sum(x_i[k, p] * decode[p] for p in range(len(decode))) >= 1 for k in range(N - 1))
            sp.addConstrs(sum(x_i[k, p] * decode[p] for p in range(len(decode))) <= P for k in range(N - 1))
            sp.addConstrs(
                sum(x_i[0, p] * decode[p] for p in range(len(decode))) <= sum(
                    x_i[k, p] * decode[p] for p in range(len(decode))) for k in range(1, N - 1))

            sp.addConstr(V[0] == max(-u[i][0], 0))
            sp.addConstr(I[0] == max(u[i][0], 0))

            for k in range(1, N):
                tmp = V[k - 1] + ksi[i][k - 1] * (1 - t[k - 1]) + u[i][k - 1] - u[i][k] - sum(
                    x_i[k - 1, p] * decode[p] for p in range(len(decode))) / trans
                sp.addConstr(V[k] - I[k] == tmp)

            sp.addConstr(t[0] == 0)
            sp.addConstr(W[0] == 0)
            for k in range(N):
                sp.addConstr(V[k] <= wait_max_V[i][k] * v_1[k])
                sp.addConstr(I[k] <= wait_max_I[i][k] * (1 - v_1[k]))
                # W[i,k]>=Y[i,k]-(-u[i,k])^{+}
                sp.addConstr(W[k] >= Y[k] - max(-u[i][k], 0))

                # Y=min(V,W_bar+(-u_k)^+)约束线性化
                sp.addConstr(Y[k] <= W_bar + max(-u[i][k], 0))
                sp.addConstr(Y[k] <= V[k])
                sp.addConstr(Y[k] >= (W_bar + max(-u[i][k], 0)) * t[k])
                sp.addConstr(Y[k] >= V[k] - wait_max_V[i][k] * t[k])
                H = W_bar + max(-u[i][k], 0)
                M_eta = max(0.0, wait_max_V[i][k] - H + eta[i,k])
                sp.addConstr(V[k] <= H - eta[i,k] + M_eta * t[k])

                # # Y=max(0,V_k - max{0, -u_k})约束线性化
                # Y[i, k] >= 0
                # Y[i, k] >= V[i, k] - max(-u[i][k], 0)
                # Y[i, k] <= bigM * delta
                # Y[i, k] <= V_k - max{0, -u_k} + (1-delta)*bigM
                # sp.addConstr(Y[k] >= V[k] - max(-u[i][k], 0))  # 求解器会让Y>max(0,V_k - max{0, -u_k})
                # sp.addConstr(Y[k] <= wait_max_V[i][k] * v_2[k])
                # sp.addConstr(Y[k] <= V[k] - max(-u[i][k], 0) + wait_max_V[i][k] * (1 - v_2[k]))
                #
                # sp.addConstr(W[k] <= W_bar)
                # sp.addConstr(W[k] <= Y[k])
                # sp.addConstr(W[k] >= W_bar * t[k])
                # sp.addConstr(W[k] >= Y[k] - wait_max_V[i][k] * t[k])

            sp.addConstr(O >= (V[N - 1] + ksi[i][N - 1] * (1 - t[N - 1]) - T + u[i][N - 1] + sum(
                x_i[k, p] * decode[p] for p in range(len(decode)) for k in range(N - 1)) / trans))
            sp.Params.OutputFlag = 0
            sp.Params.MIPGap = 0
            sp.Params.MIPGapAbs = 0
            try:
                sp.Params.TimeLimit = remaining_time(case_start, TimeLimit)
                sp.optimize()
                if sp.Status == GRB.TIME_LIMIT:
                    raise TotalTimeLimitReached()
            except TotalTimeLimitReached:
                sp.dispose()
                raise
            if sp.Status != GRB.OPTIMAL:
                sp.dispose()
                raise RuntimeError("Scenario-ranking problem did not solve to optimality")

            opt_x_i = np.zeros(N - 1)
            for k in range(N - 1):
                opt_x_i[k] = sum(round(x_i[k, p].x, 0) * decode[p] for p in range(len(decode))) / trans

            val = sp.ObjVal
            bound = sp.ObjBound
            sp.dispose()
            return val, opt_x_i, bound


        def Clu_SP_deduce(x, i):
            if not E3:
                raise RuntimeError("E3 recursion is disabled")
            V = [0 for j in range(N)]
            Y = [0 for j in range(N)]
            I = [0 for j in range(N)]
            W = [0 for j in range(N)]
            t = [0 for j in range(N)]
            O = 0

            for k in range(N):
                if k == 0:
                    V[0] = max(-u[i][0], 0)
                    I[0] = max(u[i][0], 0)
                if k >= 1:
                    tmp = V[k - 1] + ksi[i][k - 1] * (1 - t[k - 1]) + u[i][k - 1] - u[i][k] - x[k - 1]
                    if tmp > 0:
                        V[k] = tmp
                    if tmp < 0:
                        I[k] = -tmp

                Y[k] = max(V[k] - max(-u[i][k], 0), 0)
                if reaches_limit(Y[k], W_bar):
                    t[k] = 1
                W[k] = min(Y[k], W_bar)

            O = max(V[N - 1] + ksi[i][N - 1] * (1 - t[N - 1]) - T + sum(x) + u[i][N - 1], 0)

            obj = 0
            for k in range(N):
                obj += (b_show[i][k] * (alpha * W[k] + theta * t[k]) + beta * I[k])
            obj += gamma * O

            return obj


        def integer_init(x, i, SP):
            V = SP.addVars(N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
            Y = SP.addVars(N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
            I = SP.addVars(N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
            W = SP.addVars(N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
            t = SP.addVars(N, vtype=GRB.BINARY)
            v_1 = SP.addVars(N, vtype=GRB.BINARY)
            O = SP.addVar(lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)

            obj = 0
            for k in range(N):
                obj += b_show[i][k] * (alpha * W[k] + theta * t[k]) + beta * I[k]
            obj += gamma * O
            SP.setObjective(obj, sense=GRB.MINIMIZE)

            SP.addConstr(V[0] == max(-u[i][0], 0))
            SP.addConstr(I[0] == max(u[i][0], 0))
            for k in range(1, N):
                tmp = V[k - 1] + ksi[i][k - 1] * (1 - t[k - 1]) + u[i][k - 1] - u[i][k] - x[k - 1]
                SP.addConstr(V[k] - I[k] == tmp)

            SP.addConstr(t[0] == 0)
            SP.addConstr(W[0] == 0)
            for k in range(N):
                SP.addConstr(V[k] <= wait_max_V[i][k] * v_1[k])
                SP.addConstr(I[k] <= wait_max_I[i][k] * (1 - v_1[k]))

                SP.addConstr(W[k] >= Y[k] - max(-u[i][k], 0))
                SP.addConstr(Y[k] <= W_bar + max(-u[i][k], 0))
                SP.addConstr(Y[k] <= V[k])
                SP.addConstr(Y[k] >= (W_bar + max(-u[i][k], 0)) * t[k])
                SP.addConstr(Y[k] >= V[k] - wait_max_V[i][k] * t[k])
                H = W_bar + max(-u[i][k], 0)
                M_eta = max(0.0, wait_max_V[i][k] - H + eta[i,k])
                SP.addConstr(V[k] <= H - eta[i,k] + M_eta * t[k])

            SP.addConstr(O >= (V[N - 1] + ksi[i][N - 1] * (1 - t[N - 1]) - T + sum(x) + u[i][N - 1]))
            SP.update()
            return V, Y, I, W, t, v_1, O


        def integer_change(x, i, model):
            for k in range(1, N):
                model.getConstrs()[k + 1].RHS = ksi[i][k - 1] + u[i][k - 1] - u[i][k] - x[k - 1]
            model.getConstrs()[-1].RHS = ksi[i][N - 1] - T + sum(x) + u[i][N - 1]
            model.update()

        def integer_value(model):
            model.Params.OutputFlag = 0
            model.Params.MIPGap = 0
            model.Params.MIPGapAbs = 0
            model.Params.TimeLimit = remaining_time(case_start, TimeLimit)
            model.optimize()
            if model.Status == GRB.TIME_LIMIT:
                raise TotalTimeLimitReached()
            if model.Status != GRB.OPTIMAL:
                raise RuntimeError(f"Integer subproblem did not solve to optimality: {model.Status}")
            return model.ObjVal

        def evaluate_schedule(steps, details=False, scenario_costs=False):
            """Exact fixed-x MILPs on ALL original scenarios; no E3 recursion."""
            x = np.asarray(steps, dtype=int) / trans
            q = np.empty(S)
            if details:
                vv, yy, ii, ww, tt, v1 = (np.empty((S, N)) for _ in range(6))
                oo = np.empty(S)
            for j in range(S):
                if preprocess_SP[j] is None:
                    m = gp.Model("PreprocessingIntegerSubproblem")
                    preprocess_SP[j] = m
                    configure_model(m)
                    preprocess_vars[j] = integer_init(x, j, m)
                else:
                    m = preprocess_SP[j]
                    integer_change(x, j, m)
                q[j] = integer_value(m)
                if details:
                    Vj, Yj, Ij, Wj, tj, v1j, Oj = preprocess_vars[j]
                    for target, variables in zip((vv, yy, ii, ww, tt, v1),
                                                 (Vj, Yj, Ij, Wj, tj, v1j)):
                        target[j] = [variables[k].X for k in range(N)]
                    oo[j] = Oj.X
            if details:
                return q, vv, yy, ii, ww, np.rint(tt).astype(int), oo, np.rint(v1).astype(int)
            if scenario_costs:
                return q
            return float(q.mean())

        time_start = time.perf_counter()  # 求解计时开始
        opp_cost = np.zeros((S, S))
        scenario_schedules = np.zeros((S, N - 1))
        scenario_optimal_costs = np.zeros(S)
        scenario_bounds = np.zeros(S)
        evaluation_cache = {}
        for i in range(S):
            remaining_time(case_start, TimeLimit)
            scenario_optimal_costs[i], opt_x_i, scenario_bounds[i] = Clu_get_lb(i)
            scenario_schedules[i] = opt_x_i
            steps_i = np.rint(opt_x_i * trans).astype(int)
            key_i = tuple(steps_i)
            if key_i not in evaluation_cache:
                evaluation_cache[key_i] = evaluate_schedule(steps_i, scenario_costs=True)
            opp_cost[i] = evaluation_cache[key_i]
            if not np.isclose(opp_cost[i,i], scenario_optimal_costs[i], rtol=1e-6, atol=1e-7):
                raise RuntimeError(f"Scenario {i}: single-scenario optimum and fixed-x MILP costs disagree")
            if (i+1) % 100 == 0 or i+1 == S:
                print(f"Scenario ranking: {i+1}/{S}", flush=True)
        del evaluation_cache

        def warm_start_steps():
            if WARM_START == "off":
                return None
            if WARM_START != "reuse":
                raise ValueError("Invalid WARM_START")
            # Row i of opp_cost already contains the cost of schedule i on all S scenarios.
            ranked = np.argsort(opp_cost.mean(axis=1), kind="stable")
            steps = np.rint(scenario_schedules[ranked[0]] * trans).astype(int)
            candidates = [steps] + [np.full(N-1, j, dtype=int) for j in range(1, P+1)]
            def feasible(a):
                return np.all((a >= 1) & (a <= P)) and np.all(a[0] <= a[1:])
            candidates = [a for a in candidates if feasible(a)]
            warm_cache = {}
            def cost(a):
                remaining_time(case_start, TimeLimit)
                key = tuple(a)
                if key not in warm_cache:
                    warm_cache[key] = evaluate_schedule(a)
                return warm_cache[key]
            best = min(candidates, key=cost).copy()
            value = cost(best)
            # Deterministic coordinate descent: test all grid values at each coordinate.
            for _ in range(WARM_LOCAL_PASSES):
                improved = False
                for k in range(N-1):
                    best_k = best.copy()
                    for j in range(1, P+1):
                        trial = best.copy(); trial[k] = j
                        if not feasible(trial):
                            continue
                        q = cost(trial)
                        if q < value - 1e-10:
                            best_k, value, improved = trial, q, True
                    best = best_k
                if not improved:
                    break
            return best

        initial_steps = warm_start_steps()
        initial_details = None
        if initial_steps is not None:
            initial_details = evaluate_schedule(initial_steps, details=True)
            print("Warm start minutes:", initial_steps * D, "full-sample objective:",
                  float(initial_details[0].mean()) * unit, flush=True)
        # All original-scenario models have served their purpose. Callback models
        # are built separately after the scenario partition, as in the source.
        for m in preprocess_SP:
            if m is not None:
                m.dispose()
        preprocess_SP.clear()
        preprocess_vars.clear()

        # E1 only: retain the S_ scenarios with the largest importance metric.
        if E1:
            effect_cost = opp_cost.sum(axis=1)
            effected_cost = opp_cost.sum(axis=0)
            cost = effect_cost + effected_cost
            order = np.argsort(-cost, kind="stable")
            mp_idx, sp_idx = order[:S_], order[S_:]
        else:
            mp_idx, sp_idx = np.empty(0, dtype=int), np.arange(S)

        # Retain the same scenario order in every input, including b_show.
        u1, ksi1, b_show1 = raw['u'][mp_idx], raw['ksi'][mp_idx], raw['b'][mp_idx]
        u2, ksi2, b_show2 = raw['u'][sp_idx], raw['ksi'][sp_idx], raw['b'][sp_idx]
        if (len(mp_idx) != S_ or len(sp_idx) != S - S_
                or not np.array_equal(np.sort(np.concatenate((mp_idx, sp_idx))), np.arange(S))):
            raise ValueError("Retained and non-retained scenarios must partition the original sample")
        time_end = time.perf_counter()
        print("Scenario selection seconds:", time_end - time_start)
        print("=================Start Running====================")
        u, ksi, b_show = u2, ksi2, b_show2
        eta1, eta = eta_all[mp_idx], eta_all[sp_idx]

        # bigM计算
        wait_max_V1 = [[0 for k in range(N)] for i in range(S_)]
        wait_max_I1 = [[0 for k in range(N)] for i in range(S_)]
        wait_max_V = [[0 for k in range(N)] for i in range(S - S_)]
        wait_max_I = [[0 for k in range(N)] for i in range(S - S_)]
        for i in range(S_):
            remaining_time(case_start, TimeLimit)
            for k in range(N):
                wait_max_V1[i][k] = sum(ksi1[i][j] + max(u1[i][j], 0) for j in range(k)) + sum(
                    max(-u1[i][j], 0) for j in range(k + 1))
                wait_max_I1[i][k] = max(u1[i][0], 0) if k == 0 else P/trans + max(-u1[i][k - 1], 0) + max(u1[i][k], 0)
        for i in range(S - S_):
            remaining_time(case_start, TimeLimit)
            for k in range(N):
                wait_max_V[i][k] = sum(ksi[i][j] + max(u[i][j], 0) for j in range(k)) + sum(
                    max(-u[i][j], 0) for j in range(k + 1))
                wait_max_I[i][k] = max(u[i][0], 0) if k == 0 else P/trans + max(-u[i][k - 1], 0) + max(u[i][k], 0)



        ## 初始化
        curr_x = np.zeros(N - 1)  # scaled appointment intervals (6-minute grid)
        SLP_opt_obj = np.zeros(S - S_)  # 单场景下子问题线性松弛问题目标函数值
        SP_obj_deduce = np.zeros(S - S_)
        E_SP_obj = []  # 第二阶段期望目标函数值
        E_SLP_obj = []  # 第二阶段松弛问题期望目标函数值
        SLP = [0 for i in range(S - S_)]
        SP = [None for i in range(S - S_)] if not E3 else []
        ## 记录对偶信息
        b = np.zeros((S - S_, N - 1))
        n = np.zeros(S - S_)
        #
        V_LP = []
        V_set = []
        Q_cache = {}
        cut_counts = np.zeros(3, dtype=int)  # scenario-specific, aggregate, integer


        def SP_deduce(x, i):
            if not E3:
                raise RuntimeError("E3 recursion is disabled")
            V = [0 for j in range(N)]
            Y = [0 for j in range(N)]
            I = [0 for j in range(N)]
            W = [0 for j in range(N)]
            t = [0 for j in range(N)]
            O = 0

            for k in range(N):
                if k == 0:
                    V[0] = max(-u[i][0], 0)
                    I[0] = max(u[i][0], 0)
                if k >= 1:
                    tmp = V[k - 1] + ksi[i][k - 1] * (1 - t[k - 1]) + u[i][k - 1] - u[i][k] - x[k - 1]
                    if tmp > 0:
                        V[k] = tmp
                    if tmp < 0:
                        I[k] = -tmp

                Y[k] = max(V[k] - max(-u[i][k], 0), 0)
                if reaches_limit(Y[k], W_bar):
                    t[k] = 1
                W[k] = min(Y[k], W_bar)

            O = max(V[N - 1] + ksi[i][N - 1] * (1 - t[N - 1]) - T + sum(x) + u[i][N - 1], 0)

            obj = 0
            for k in range(N):
                obj += (b_show[i][k] * (alpha * W[k] + theta * t[k]) + beta * I[k])
            obj += gamma * O

            return obj


        def SP_init(x, i, SLP):
            V = SLP.addVars(N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
            Y = SLP.addVars(N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
            I = SLP.addVars(N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
            W = SLP.addVars(N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
            t = SLP.addVars(N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
            v_1 = SLP.addVars(N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
            v_2 = SLP.addVars(N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
            O = SLP.addVar(lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)

            obj = 0
            for k in range(N):
                obj += b_show[i][k] * (alpha * W[k] + theta * t[k]) + beta * I[k]
            obj += gamma * O
            SLP.setObjective(obj, sense=GRB.MINIMIZE)

            SLP.addConstr(V[0] == max(-u[i][0], 0))
            SLP.addConstr(I[0] == max(u[i][0], 0))
            for k in range(1, N):
                tmp = V[k - 1] + ksi[i][k - 1] * (1 - t[k - 1]) + u[i][k - 1] - u[i][k] - x[k - 1]
                SLP.addConstr(V[k] - I[k] == tmp)

            SLP.addConstr(t[0] == 0)
            SLP.addConstr(W[0] == 0)
            for k in range(N):
                SLP.addConstr(V[k] <= wait_max_V[i][k] * v_1[k])
                SLP.addConstr(I[k] <= wait_max_I[i][k] * (1 - v_1[k]))
                # SLP.addConstr(Y[k] >= V[k] - max(-u[i][k], 0))
                # SLP.addConstr(Y[k] <= wait_max_V[i][k] * v_2[k])
                # SLP.addConstr(Y[k] <= V[k] - max(-u[i][k], 0) + wait_max_V[i][k] * (1 - v_2[k]))
                # SLP.addConstr(W[k] <= W_bar)
                # SLP.addConstr(W[k] <= Y[k])
                # SLP.addConstr(W[k] >= W_bar * t[k])
                # SLP.addConstr(W[k] >= Y[k] - wait_max_V[i][k] * t[k])
                # SLP.addConstr(t[k] <= 1)
                # SLP.addConstr(v_1[k] <= 1)
                # SLP.addConstr(v_2[k] <= 1)

                SLP.addConstr(W[k] >= Y[k] - max(-u[i][k], 0))
                SLP.addConstr(Y[k] <= W_bar + max(-u[i][k], 0))
                SLP.addConstr(Y[k] <= V[k])
                SLP.addConstr(Y[k] >= (W_bar + max(-u[i][k], 0)) * t[k])
                SLP.addConstr(Y[k] >= V[k] - wait_max_V[i][k] * t[k])
                H = W_bar + max(-u[i][k], 0)
                M_eta = max(0.0, wait_max_V[i][k] - H + eta[i,k])
                SLP.addConstr(V[k] <= H - eta[i,k] + M_eta * t[k])
                SLP.addConstr(t[k] <= 1)
                SLP.addConstr(v_1[k] <= 1)

            SLP.addConstr(O >= (V[N - 1] + ksi[i][N - 1] * (1 - t[N - 1]) - T + sum(x) + u[i][N - 1]))
            SLP.update()


        def SP_change(x, i, SLP):
            for k in range(1, N):
                SLP.getConstrs()[k + 1].RHS = ksi[i][k - 1] + u[i][k - 1] - u[i][k] - x[k - 1]
            SLP.getConstrs()[-1].RHS = ksi[i][N - 1] - T + sum(x) + u[i][N - 1]
            SLP.update()


        def SLP_solver(i, SLP):
            m = SLP
            m.Params.OutputFlag = 0
            m.Params.TimeLimit = remaining_time(case_start, TimeLimit)
            m.optimize()
            if m.Status == GRB.TIME_LIMIT:
                raise TotalTimeLimitReached()
            if m.Status != GRB.OPTIMAL:
                raise RuntimeError("LP subproblem did not solve to optimality")
            SLP_opt_obj[i] = m.objVal
            for k in range(N - 1):
                b[i][k] = m.getConstrs()[2 + k].pi
            n[i] = m.getConstrs()[-1].pi


        def solConvert(curr_y):
            curr_y_convert = curr_y.reshape(N - 1, BITS)
            for k in range(N - 1):
                curr_x[k] = sum(curr_y_convert[k][p] * D_hat[p] for p in range(BITS))
            return curr_y_convert, curr_x


        def Solve_Lag_Sp(i, lam_s, seconds):
            mip = gp.Model("LagrangianSP")
            configure_model(mip)
            V = mip.addVars(N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
            Y = mip.addVars(N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
            I = mip.addVars(N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS, name='I')
            W = mip.addVars(N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS, name='W')
            t = mip.addVars(N, vtype=GRB.BINARY, name='t')
            v_1 = mip.addVars(N, vtype=GRB.BINARY)
            # v_2 = mip.addVars(N, vtype=GRB.BINARY)
            O = mip.addVar(lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS, name='0')
            x = mip.addVars(N - 1, len(decode), vtype=GRB.BINARY, name='x')
            intervals = [gp.quicksum(x[k, p] * int(decode[p]) / trans
                                     for p in range(len(decode))) for k in range(N - 1)]

            obj = gamma * O
            for k in range(N):
                obj += b_show[i][k] * (alpha * W[k] + theta * t[k]) + beta * I[k]
            obj -= sum(lam_s[k] * intervals[k] for k in range(N - 1))
            mip.setObjective(obj, sense=GRB.MINIMIZE)

            mip.addConstrs(intervals[k] >= 1/trans for k in range(N - 1))
            mip.addConstrs(intervals[k] <= P/trans for k in range(N - 1))
            mip.addConstrs(
                intervals[0] <= intervals[k] for k in
                range(1, N - 1))
            mip.addConstr(V[0] == max(-u[i][0], 0))
            mip.addConstr(I[0] == max(u[i][0], 0))
            # mip.addConstr(Y[0] == 0)  # 从max{到达时间，预约时间}时刻到可以接受服务的时间
            mip.addConstr(W[0] == 0)  # max{W_bar, 从max{到达时间，预约时间}时刻到可以接受服务的时间}
            mip.addConstr(t[0] == 0)  # 第一个患者不会转诊

            for k in range(1, N):
                tmp = V[k - 1] + ksi[i][k - 1] * (1 - t[k - 1]) + u[i][k - 1] - u[i][k] - intervals[k - 1]
                mip.addConstr(V[k] - I[k] == tmp)

            for k in range(N):
                mip.addConstr(V[k] <= wait_max_V[i][k] * v_1[k])
                mip.addConstr(I[k] <= wait_max_I[i][k] * (1 - v_1[k]))
                # mip.addConstr(Y[k] >= V[k] - max(-u[i][k], 0))
                # mip.addConstr(Y[k] <= wait_max_V[i][k] * v_2[k])
                # mip.addConstr(Y[k] <= V[k] - max(-u[i][k], 0) + wait_max_V[i][k] * (1 - v_2[k]))
                # mip.addConstr(W[k] <= W_bar)
                # mip.addConstr(W[k] <= Y[k])
                # mip.addConstr(W[k] >= W_bar * t[k])
                # mip.addConstr(W[k] >= Y[k] - wait_max_V[i][k] * t[k])
                mip.addConstr(W[k] >= Y[k] - max(-u[i][k], 0))
                mip.addConstr(Y[k] <= W_bar + max(-u[i][k], 0))
                mip.addConstr(Y[k] <= V[k])
                mip.addConstr(Y[k] >= (W_bar + max(-u[i][k], 0)) * t[k])
                mip.addConstr(Y[k] >= V[k] - wait_max_V[i][k] * t[k])
                H = W_bar + max(-u[i][k], 0)
                M_eta = max(0.0, wait_max_V[i][k] - H + eta[i,k])
                mip.addConstr(V[k] <= H - eta[i,k] + M_eta * t[k])

            mip.addConstr(O >= (V[N - 1] + ksi[i][N - 1] * (1 - t[N - 1]) - T + sum(intervals) + u[i][N - 1]))
            mip.Params.OutputFlag = 0
            mip.Params.MIPGap = 0
            mip.Params.MIPGapAbs = 0
            try:
                mip.Params.TimeLimit = remaining_time(
                    case_start, TimeLimit, min(ROOT_LAG_SECONDS, seconds))
                mip.optimize()
                # For minimization, ObjBound is a valid lower bound on the
                # Lagrangian minimum; ObjVal alone need not be one.
                if mip.Status not in (GRB.OPTIMAL, GRB.TIME_LIMIT):
                    return None
                val = float(mip.ObjBound)
                return val if np.isfinite(val) and abs(val) < 1e100 else None
            finally:
                mip.dispose()


        def evaluate_LP(model, x):
            # Both MIPSOL and MIPNODE can be the first callback.
            # Initialise each LP once, independently of _solNum.
            for i in range(S - S_):
                remaining_time(case_start, TimeLimit)
                if not model._lp_initialized:
                    SP_init(x, i, SLP[i])
                else:
                    SP_change(x, i, SLP[i])
                SLP_solver(i, SLP[i])
            model._lp_initialized = True


        def my_callback(model, where):
            if where == gp.GRB.Callback.MIPSOL:
                # ==============================================================
                values = model.cbGetSolution(model._y)
                curr_y = np.rint(np.array([values[k, p] for k in range(N - 1) for p in range(BITS)]))
                curr_z = model.cbGetSolution(model._z)
                curr_zs = model.cbGetSolution(model._zs)
                curr_y_convert, curr_x = solConvert(curr_y)
                MP._solNum += 1
                # condition for satisfied integer solution
                key = tuple(np.round(curr_x, 3))
                if key in Q_cache:
                    q = Q_cache[key]
                    if curr_z < q - 1e-8:
                        idx_1 = np.array(np.where(curr_y_convert >= 0.9))
                        idx_0 = np.array(np.where(curr_y_convert <= 0.1))
                        model.cbLazy(model._z >= max(0.0, q - L) * (
                            sum(model._y[k, p] for k, p in zip(idx_1[0], idx_1[1]))
                            - sum(model._y[k, p] for k, p in zip(idx_0[0], idx_0[1]))
                            - idx_1.shape[1] + 1) + L)
                        cut_counts[2] += 1
                    return

                # if no sg cuts, then add them without adding integer cut
                if list(np.round(curr_x, 3)) not in V_LP:
                    # add x to V_LP
                    V_LP.append(list(np.round(curr_x, 3)))
                    # compute Q_lp, and subgradient cut info
                    evaluate_LP(model, curr_x)

                    if E2:
                        # Scenario-specific cuts: relative violation, then Top-K.
                        z_values = np.array([curr_zs[i] for i in range(S - S_)])
                        idx_set = select_strongly_violated(SLP_opt_obj, z_values, K, epsilon)
                        for idx in idx_set:
                            idx = int(idx)
                            cut_counts[0] += 1
                            model.cbLazy(model._zs[idx] >= SLP_opt_obj[idx] +
                                         sum((n[idx] - b[idx][k]) *
                                             (sum(model._y[k, p] * D_hat[p] for p in range(BITS)) - curr_x[k])
                                             for k in range(N - 1)))

                    # single cuts
                    E_SLP_obj.append(sum(SLP_opt_obj) / S)
                    if curr_z < E_SLP_obj[-1] - 1e-5:
                        # add sg cut and return if z < Q_LP
                        n_ = sum(n[i] for i in range(S - S_)) / S
                        bk_ = sum(b[i] for i in range(S - S_)) / S

                        cut_counts[1] += 1
                        model.cbLazy(model._z >= E_SLP_obj[-1] + \
                                     sum((n_ - bk_[k]) * (sum(model._y[k, p] * D_hat[p] for p in range(BITS)) - sum(
                                         curr_y_convert[k, p] * D_hat[p] for p in range(BITS))) for k in range(N - 1)) \
                                     )
                        return

                # integer optimality cut Q value
                for i in range(S - S_):
                    remaining_time(case_start, TimeLimit)
                    if E3:
                        SP_obj_deduce[i] = SP_deduce(curr_x, i)
                    else:
                        if SP[i] is None:
                            SP[i] = gp.Model("IntegerSubproblem")
                            configure_model(SP[i])
                            integer_init(curr_x, i, SP[i])
                        else:
                            integer_change(curr_x, i, SP[i])
                        SP_obj_deduce[i] = integer_value(SP[i])
                E_SP_obj.append(sum(SP_obj_deduce) / S)
                if E_SP_obj[-1] < L - 1e-7:
                    raise RuntimeError("Integer recourse below scenario lower bound")
                # 更新V
                V_set.append(list(np.round(curr_x, 3)))
                Q_cache[key] = E_SP_obj[-1]
                # 若添加了次梯度切割，添加 integer optimality cut
                if curr_z < E_SP_obj[-1] - 1e-8:
                    # 添加 integer optimality cut
                    idx_1 = np.array(np.where(curr_y_convert >= 0.9))
                    idx_0 = np.array(np.where(curr_y_convert <= 0.1))

                    cut_counts[2] += 1
                    model.cbLazy(model._z >= max(0.0, E_SP_obj[-1] - L) * \
                                 (sum(model._y[k, p] for k, p in zip(idx_1[0], idx_1[1])) \
                                  - sum(model._y[k, p] for k, p in zip(idx_0[0], idx_0[1])) \
                                  - idx_1.shape[1] + 1) + L)

                    return
                print("Did not meet any conditions!")


            elif where == GRB.Callback.MIPNODE:
                if not ROOT_ACCELERATION or model.cbGet(GRB.Callback.MIPNODE_NODCNT) != 0:
                    return
                if model.cbGet(GRB.Callback.MIPNODE_STATUS) != GRB.OPTIMAL:
                    return
                if len(RootBound) >= ROOT_MAX_ROUNDS or root_seconds[0] >= ROOT_BUDGET_SECONDS:
                    return
                started = time.perf_counter()
                node_y = model.cbGetNodeRel(model._y)
                root_x = np.array([[node_y[k,p] for p in range(BITS)] for k in range(N-1)]) @ np.asarray(D_hat)
                node_zs = model.cbGetNodeRel(model._zs)
                z_values = np.array([node_zs[i] for i in range(S-S_)])
                RootBound.append(model.cbGet(GRB.Callback.MIPNODE_OBJBND))
                evaluate_LP(model, root_x)
                gradients = n[:, None] - b
                violations = SLP_opt_obj - z_values
                x_expr = model._x_expr
                # Ordinary cuts in EVERY round; all violated scenarios are considered.
                for i in np.flatnonzero(violations > ROOT_TOL):
                    i = int(i)
                    model.cbLazy(model._zs[i] >= float(SLP_opt_obj[i]) + gp.quicksum(
                        float(gradients[i,k]) * (x_expr[k] - float(root_x[k])) for k in range(N-1)))
                    root_cut_counts[0] += 1
                # After three ordinary rounds, or if the root bound stagnates, strengthen cuts.
                if len(RootBound) >= ROOT_ORDINARY_ROUNDS or (len(RootBound) >= 2 and RootBound[-1] <= RootBound[-2]+ROOT_TOL):
                    # Even nonviolated ordinary cuts may become violated after strengthening.
                    for i in np.argsort(-violations, kind="stable")[:ROOT_LAG_TOP_K]:
                        remaining = ROOT_BUDGET_SECONDS - root_seconds[0] - (time.perf_counter()-started)
                        if remaining <= 0.01:
                            break
                        i = int(i)
                        lam_s = gradients[i].copy()
                        bound = Solve_Lag_Sp(i, lam_s, remaining)
                        if bound is None:
                            continue
                        # The ordinary cut is retained; add only a strictly stronger, violated cut.
                        ordinary_intercept = float(SLP_opt_obj[i] - lam_s @ root_x)
                        if bound > ordinary_intercept + ROOT_TOL and bound + float(lam_s @ root_x) > z_values[i] + ROOT_TOL:
                            model.cbLazy(model._zs[i] >= bound + gp.quicksum(float(lam_s[k])*x_expr[k] for k in range(N-1)))
                            root_cut_counts[1] += 1
                root_seconds[0] += time.perf_counter()-started
                print(f"Root round {len(RootBound)}: ordinary={root_cut_counts[0]}, strengthened={root_cut_counts[1]}, seconds={root_seconds[0]:.2f}", flush=True)

        ## main:
        time_start = time.perf_counter()  # 求解计时开始

        RootBound = []
        root_cut_counts = np.zeros(2, dtype=int)
        root_seconds = [0.0]
        # Identical scenario minimisation was already performed before scenario selection.
        Ls = scenario_bounds[sp_idx].copy()
        L = float(Ls.sum() / S)

        for i in range(S - S_):
            remaining_time(case_start, TimeLimit)
            SLP[i] = gp.Model()
            configure_model(SLP[i])

        # 建立第一阶段主问题数学模型
        MP = gp.Model('MP')
        configure_model(MP)
        # z_s for scenario s
        z = MP.addVar(lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
        y = MP.addVars(N - 1, BITS, vtype=GRB.BINARY, name='y')

        # retain some vars
        zs = MP.addVars(S - S_, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
        V = MP.addVars(S_, N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
        Y = MP.addVars(S_, N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
        I = MP.addVars(S_, N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
        W = MP.addVars(S_, N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
        t = MP.addVars(S_, N, vtype=GRB.BINARY)
        v_1 = MP.addVars(S_, N, vtype=GRB.BINARY)
        # v_2 = MP.addVars(S_, N, vtype=GRB.BINARY)
        O = MP.addVars(S_, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)

        # V0 = MP.addVars(N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
        # Y0 = MP.addVars(N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
        # I0 = MP.addVars(N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
        # W0 = MP.addVars(N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
        # t0 = MP.addVars(N, lb=0, ub=1, vtype=GRB.CONTINUOUS)
        # v_10 = MP.addVars(N, lb=0, ub=1, vtype=GRB.CONTINUOUS)
        # # v_20 = MP.addVars(N, lb=0, ub=1, vtype=GRB.CONTINUOUS)
        # O0 = MP.addVar(lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)

        obj = 0
        for i in range(S_):
            remaining_time(case_start, TimeLimit)
            for k in range(N):
                obj += b_show1[i][k] * (alpha * W[i, k] + theta * t[i, k]) + beta * I[i, k]
            obj += gamma * O[i]
        obj = obj / S

        MP.setObjective(obj + z, sense=GRB.MINIMIZE)
        MP.addConstrs(V[i, 0] == max(-u1[i][0], 0) for i in range(S_))
        MP.addConstrs(I[i, 0] == max(u1[i][0], 0) for i in range(S_))
        # MP.addConstrs(Y[i, 0] == 0 for i in range(S_))  # 从max{到达时间，预约时间}时刻到可以接受服务的时间
        MP.addConstrs(W[i, 0] == 0 for i in range(S_))  # max{W_bar, 从max{到达时间，预约时间}时刻到可以接受服务的时间}
        MP.addConstrs(t[i, 0] == 0 for i in range(S_))  # 第一个患者不会转诊

        for i in range(S_):
            remaining_time(case_start, TimeLimit)
            for k in range(1, N):
                tmp = V[i, k - 1] + ksi1[i][k - 1] * (1 - t[i, k - 1]) + u1[i][k - 1] - u1[i][k] - sum(
                    D_hat[p] * y[k - 1, p] for p in range(BITS))
                MP.addConstr(V[i, k] - I[i, k] == tmp)
            for k in range(N):
                # V[i,k]*I[i,k]=0 线性化法
                MP.addConstr(V[i, k] <= wait_max_V1[i][k] * v_1[i, k])
                MP.addConstr(I[i, k] <= wait_max_I1[i][k] * (1 - v_1[i, k]))

                # # Y=max(0,V_k - max{0, -u_k})约束线性化
                # Y[i, k] >= 0
                # Y[i, k] >= V[i, k] - max(-u[i][k], 0)
                # Y[i, k] <= bigM * delta
                # Y[i, k] <= V_k - max{0, -u_k} + (1-delta)*bigM
                # MP.addConstr(Y[i, k] >= V[i, k] - max(-u1[i][k], 0))  # 求解器会让Y>max(0,V_k - max{0, -u_k})
                # MP.addConstr(Y[i, k] <= wait_max_V1[i][k] * v_2[i, k])
                # MP.addConstr(Y[i, k] <= V[i, k] - max(-u1[i][k], 0) + wait_max_V1[i][k] * (1 - v_2[i, k]))
                #
                # MP.addConstr(W[i, k] <= W_bar)
                # MP.addConstr(W[i, k] <= Y[i, k])
                # MP.addConstr(W[i, k] >= W_bar * t[i, k])
                # MP.addConstr(W[i, k] >= Y[i, k] - wait_max_V1[i][k] * t[i, k])
                MP.addConstr(W[i, k] >= Y[i, k] - max(-u1[i][k], 0))
                MP.addConstr(Y[i, k] <= W_bar + max(-u1[i][k], 0))
                MP.addConstr(Y[i, k] <= V[i, k])
                MP.addConstr(Y[i, k] >= (W_bar + max(-u1[i][k], 0)) * t[i, k])
                MP.addConstr(Y[i, k] >= V[i, k] - wait_max_V1[i][k] * t[i, k])
                H = W_bar + max(-u1[i][k], 0)
                M_eta = max(0.0, wait_max_V1[i][k] - H + eta1[i,k])
                MP.addConstr(V[i, k] <= H - eta1[i,k] + M_eta * t[i, k])

            # 加班时间O约束
            # x = sum(D_hat[p]*x[k,p] for p in range(2*unit))
            MP.addConstr(O[i] >= (V[i, N - 1] + ksi1[i][N - 1] * (1 - t[i, N - 1]) - T + sum(
                D_hat[p] * y[k, p] for p in range(BITS) for k in range(N - 1)) + u1[i][N - 1]))

        # 人工
        # MP.addConstr(V0[0] == max(-u0[0], 0))
        # MP.addConstr(I0[0] == max(u0[0], 0))
        # MP.addConstr(W0[0] == 0)
        # MP.addConstr(t0[0] == 0)
        # for k in range(1, N):
        #     tmp = V0[k - 1] + ksi0[k - 1] * (1 - t0[k - 1]) + u0[k - 1] - u0[k] - sum(
        #         D_hat[p] * y[k - 1, p] for p in range(BITS))
        #     MP.addConstr(V0[k] - I0[k] == tmp)
        # for k in range(N):
        #     MP.addConstr(V0[k] <= wait_max_V0[k] * v_10[k])
        #     MP.addConstr(I0[k] <= wait_max_I0[k] * (1 - v_10[k]))
        #     MP.addConstr(W0[k] >= Y0[k] - max(-u0[k], 0))
        #     MP.addConstr(Y0[k] <= W_bar + max(-u0[k], 0))
        #     MP.addConstr(V0[k] >= Y0[k])
        #     MP.addConstr(Y0[k] >= (W_bar + max(-u0[k], 0)) * t0[k])
        #     MP.addConstr(Y0[k] >= V0[k] - wait_max_V0[k] * t0[k])
        # MP.addConstr(O0 >= (V0[N - 1] + ksi0[N - 1] * (1 - t0[N - 1]) - T + sum(
        #     D_hat[p] * y[k, p] for p in range(BITS) for k in range(N - 1)) + u0[N - 1]))
        #
        # obj_A = 0
        # for k in range(N):
        #     obj_A += alpha * W0[k] + theta * t0[k] + beta * I0[k]
        # obj_A += gamma * O0
        # MP.addConstr(sum(zs[i] for i in range(S - S_)) >= obj_A * (S - S_))

        MP.addConstrs(sum(int(decode[p]) * y[k, p] for p in range(BITS)) >= 1 for k in range(N - 1))
        MP.addConstrs(sum(int(decode[p]) * y[k, p] for p in range(BITS)) <= P for k in range(N - 1))
        MP.addConstrs(
            sum(D_hat[p] * y[0, p] for p in range(BITS)) <= sum(D_hat[p] * y[k, p] for p in range(BITS)) for k in range(1, N - 1))
        MP.addConstrs(zs[i] >= Ls[i] for i in range(S - S_))
        MP.addConstrs(
            zs[i] >= gamma * (sum(y[k, p] * D_hat[p] for p in range(BITS) for k in range(N - 1)) - T + u2[i][N - 1]) for i in
            range(S - S_))
        MP.addConstr(z >= sum(zs[i] for i in range(S - S_)) / S)

        MP._z = z
        MP._zs = zs
        MP._y = y
        MP._solNum = 0
        MP._lp_initialized = False
        MP._x_expr = [gp.quicksum(D_hat[p]*y[k,p] for p in range(BITS)) for k in range(N-1)]

        if initial_steps is not None:
            q, vv, yy, ii, ww, tt, oo, v1 = initial_details
            for k in range(N-1):
                for p in range(BITS):
                    y[k,p].Start = float(bool(int(initial_steps[k]) & int(decode[p])))
            # Complete MIP start: exact costs and retained-scenario variables.
            # Near-boundary solutions inconsistent with ETA are left as partial starts.
            H_all = W_bar + np.maximum(-raw['u'], 0)
            eta_ok = not np.any((tt[mp_idx] == 0) & (vv[mp_idx] > H_all[mp_idx] - eta1 + 1e-10))
            if eta_ok and np.all(q[sp_idx] >= Ls - 1e-8):
                for i, orig_i in enumerate(mp_idx):
                    for k in range(N):
                        V[i,k].Start = float(vv[orig_i,k]); Y[i,k].Start = float(yy[orig_i,k])
                        I[i,k].Start = float(ii[orig_i,k]); W[i,k].Start = float(ww[orig_i,k])
                        t[i,k].Start = float(tt[orig_i,k]); v_1[i,k].Start = float(v1[orig_i,k])
                    O[i].Start = float(oo[orig_i])
                for i, orig_i in enumerate(sp_idx):
                    zs[i].Start = float(max(q[orig_i], Ls[i]))
                z.Start = float(sum(max(q[j], Ls[i]) for i,j in enumerate(sp_idx))/S)

        MP.Params.lazyConstraints = 1
        MP.Params.LogFile = ""  # Solver progress goes to the console only.
        MP.Params.OutputFlag = 1
        MP.Params.PreCrush = 1
        callback_errors = []
        callback_timeouts = []
        def checked_callback(model, where):
            try:
                remaining_time(case_start, TimeLimit)
                my_callback(model, where)
            except TotalTimeLimitReached:
                # If a MIPSOL check is incomplete, the current candidate may
                # not be certified. Keep the bound before interrupting it.
                is_mipsol = where == GRB.Callback.MIPSOL
                bound = model.cbGet(GRB.Callback.MIPSOL_OBJBND) if is_mipsol else None
                callback_timeouts.append((is_mipsol, bound))
                model.terminate()
            except Exception as exc:
                callback_errors.append(exc)
                model.terminate()

        solve_start = time.perf_counter()
        MP.Params.TimeLimit = remaining_time(case_start, TimeLimit)
        MP.optimize(checked_callback)
        if callback_errors:
            raise RuntimeError("Optimization callback failed") from callback_errors[0]
        time_end = time.perf_counter()
        preprocessing_seconds = solve_start - case_start
        solve_seconds = time_end - solve_start
        print(f"Preprocessing seconds: {preprocessing_seconds:.3f}; "
              f"solver seconds: {solve_seconds:.3f}", flush=True)
        print("运行时间：" + str(preprocessing_seconds + solve_seconds) + "秒")
        print("MIPSOL cuts:", cut_counts, "Root cuts:", root_cut_counts, "Root seconds:", root_seconds[0], flush=True)
        try:
            record = final_result(MP, y, D_hat, N, unit, row,
                                  preprocessing_seconds, solve_seconds, raw, encoding="binary3")
        except RuntimeError:
            if not any(is_mipsol for is_mipsol, _ in callback_timeouts):
                raise
            # Never report an unaudited RMP incumbent or gap.
            record = time_limit_result(row, case_start)
            print("Deadline interrupted MIPSOL validation; no audited incumbent.", flush=True)
        if callback_timeouts:
            record["status"] = "TIME_LIMIT"
            for is_mipsol, bound in callback_timeouts:
                if is_mipsol:
                    record = interrupted_mipsol_result(record, bound)
                    break
    except TotalTimeLimitReached:
        write_row(time_limit_result(row, case_start))
    except Exception:
        write_row(dict(row, status="ERROR", runtime_seconds=time.perf_counter() - case_start,
                       objective_value=None, gap_percent=None))
        raise
    else:
        write_row(record)
    finally:
        if MP is not None:
            MP.dispose()
        for submodel in SLP + SP + preprocess_SP:
            if hasattr(submodel, "dispose"):
                submodel.dispose()


if __name__ == '__main__':
    instances = [(S, N, W, theta) for S in S_set for W in W_set
                 for N in N_set for theta in theta_set]
    for j, (S, N, W_minutes, theta_original) in enumerate(instances):
        print(f"\n=== {method}: S={S}, N={N}, W_bar={W_minutes}, theta={theta_original} ===", flush=True)
        run_instance(S, N, W_minutes, theta_original)
        if j+1 < len(instances):
            time.sleep(SLEEP_SECONDS)
