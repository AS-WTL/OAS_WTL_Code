"""Direct SAA MILP, adapted from the uploaded three-bit formulation."""
import math
import numpy as np
from utils import ETA, configure_model, alpha, beta, gamma, recursive_costs

unit = 24
D = 6
decode = 2 ** np.arange(3)[::-1]
trans = unit / D
P = int(decode.sum())
BITS = len(decode)
D_hat = decode / trans
T = 240 / unit

def boundary_margins(raw, Wbar):
    """Choose valid per-patient strict-threshold margins on the discrete grid.
    Compute reachable waiting states via integer arithmetic, allowing every
    interval in 1..7 independently (a superset of x1<=xk). Avoid excluding
    feasible physical schedules in the gap (H-ETA,H). Decimal input must be
    representable on the 1e-12 scaled-time grid, as in original rounded data.
    """
    scale = 10**12
    u, service = raw['u'], raw['ksi']
    U = np.rint(u*scale).astype(np.int64)
    A = np.rint(service*scale).astype(np.int64)
    w = int(round(Wbar*scale))
    if (np.max(np.abs(U/scale-u)) > 1e-14 or
        np.max(np.abs(A/scale-service)) > 1e-14 or abs(w/scale-Wbar)>1e-14):
        raise ValueError('Input precision exceeds verified decimal grid; inspect threshold margins.')
    if np.any(service < 0):
        raise ValueError('Negative service duration')
    grid = np.arange(1,P+1,dtype=np.int64)*int(round(scale/trans))
    S,N = U.shape
    eta = np.full((S,N), ETA)
    for i in range(S):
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



def solve_saa(raw, W_minutes, theta_original):
    """Solve one SAA instance to global optimality; return schedule and LB."""
    import gurobipy as gp
    from gurobipy import GRB
    S, N = raw['u'].shape
    MIP = None
    try:
        W_bar = W_minutes / unit
        theta = theta_original / unit
        eta = boundary_margins(raw, W_bar)
        u = raw["u"]
        b_show = raw["b"]
        ksi = raw["ksi"]
        wait_max_V = [[0 for k in range(N)] for i in range(S)]
        wait_max_I = [[0 for k in range(N)] for i in range(S)]
        for i in range(S):
            for k in range(N):
                wait_max_V[i][k] = sum(ksi[i][j] + max(u[i][j], 0) for j in range(k)) + sum(
                    max(-u[i][j], 0) for j in range(k + 1))
                wait_max_I[i][k] = max(u[i][0], 0) if k == 0 else P/trans + max(-u[i][k - 1], 0) + max(u[i][k], 0)
        MIP = gp.Model("MLP")
        configure_model(MIP)
        V = MIP.addVars(S, N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
        Y = MIP.addVars(S, N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
        I = MIP.addVars(S, N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
        W = MIP.addVars(S, N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
        t = MIP.addVars(S, N, vtype=GRB.BINARY)
        v_1 = MIP.addVars(S, N, vtype=GRB.BINARY)
        O = MIP.addVars(S, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
        x = MIP.addVars(N - 1, BITS, vtype=GRB.BINARY)
        obj = 0
        for i in range(S):
            for k in range(N):
                obj += b_show[i][k] * (alpha * W[i, k] + theta * t[i, k]) + beta * I[i, k]
            obj += gamma * O[i]
        obj = obj / S
        MIP.setObjective(obj, sense=GRB.MINIMIZE)
        MIP.addConstrs(sum(int(decode[p])*x[k,p] for p in range(BITS)) >= 1 for k in range(N - 1))
        MIP.addConstrs(sum(int(decode[p])*x[k,p] for p in range(BITS)) <= P for k in range(N - 1))
        MIP.addConstrs(
            sum(D_hat[p] * x[0, p] for p in range(BITS)) <= sum(D_hat[p] * x[k, p] for p in range(BITS)) for k in range(1, N - 1))
        MIP.addConstrs(V[i, 0] == max(-u[i][0], 0) for i in range(S))
        MIP.addConstrs(I[i, 0] == max(u[i][0], 0) for i in range(S))
        MIP.addConstrs(W[i, 0] == 0 for i in range(S))
        MIP.addConstrs(t[i, 0] == 0 for i in range(S))
        for i in range(S):
            for k in range(1, N):
                tmp = V[i, k - 1] + ksi[i][k - 1] * (1 - t[i, k - 1]) + u[i][k - 1] - u[i][k] - sum(D_hat[p]*x[k-1,p] for p in range(BITS))
                MIP.addConstr(V[i, k] - I[i, k] == tmp)
            for k in range(N):
                MIP.addConstr(V[i, k] <= wait_max_V[i][k] * v_1[i, k])
                MIP.addConstr(I[i, k] <= wait_max_I[i][k] * (1 - v_1[i, k]))
                MIP.addConstr(W[i, k] >= Y[i, k] - max(-u[i][k], 0))
                MIP.addConstr(Y[i, k] <= W_bar + max(-u[i][k], 0))
                MIP.addConstr(Y[i, k] <= V[i, k])
                MIP.addConstr(Y[i, k] >= (W_bar + max(-u[i][k], 0)) * t[i, k])
                MIP.addConstr(Y[i, k] >= V[i, k] - wait_max_V[i][k] * t[i, k])
                H = W_bar + max(-u[i][k], 0)
                M_eta = max(0.0, wait_max_V[i][k] - H + eta[i,k])
                MIP.addConstr(V[i, k] <= H - eta[i,k] + M_eta * t[i, k])
            MIP.addConstr(O[i] >= (V[i, N - 1] + ksi[i][N - 1] * (1 - t[i, N - 1]) - T + sum(
                D_hat[p]*x[k,p] for p in range(BITS) for k in range(N - 1)) + u[i][N - 1]))
        MIP.optimize()
        if MIP.Status != GRB.OPTIMAL or MIP.SolCount < 1:
            raise RuntimeError(f"SAA did not reach optimality (status={MIP.Status}).")
        if not math.isclose(MIP.ObjVal, MIP.ObjBound, rel_tol=1e-9, abs_tol=1e-9):
            raise RuntimeError("SAA objective and certified bound do not agree.")
        bits = np.rint([[x[k, p].X for p in range(BITS)] for k in range(N-1)])
        if not np.isin(bits, [0, 1]).all() or np.any(bits.sum(axis=1) < 1):
            raise RuntimeError("Invalid three-bit schedule.")
        intervals = bits @ D_hat
        if np.any(intervals[0] > intervals + 1e-10):
            raise RuntimeError("Schedule violates first-interval ordering.")
        LB = float(MIP.ObjVal * unit)
        cost = float(np.mean(recursive_costs(raw, intervals,
                     dict(W_bar_minutes=W_minutes, theta=theta_original), unit)))
        if not math.isclose(cost, LB, rel_tol=1e-7, abs_tol=1e-5):
            raise RuntimeError(f"SAA objective {LB} differs from recursive cost {cost}.")
        return intervals, LB
    finally:
        if MIP is not None:
            MIP.dispose()
