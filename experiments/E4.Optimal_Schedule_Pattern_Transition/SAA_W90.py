# -*- coding: utf-8 -*-
"""Appendix E.3. Direct SAA for Wbar = 90 minutes."""
import gurobipy as gp
from gurobipy import GRB

from e3_common import (
    BITS, D_hat, P, T, alpha, beta, gamma, decode, trans, unit,
    boundary_margins, configure_model, get_schedule, load_data, save_schedule,
)

W_minutes = 90
THETAS = (15, 45, 75, 90)
TimeLimit = 1e100
MIPGap = 0.00
MIPGapAbs = 1e-10



def run_instance(raw, eta, W_minutes, theta_original, time_limit, mip_gap, mip_gap_abs):
    """Build and solve the deterministic equivalent directly for one penalty."""
    S, N = raw["u"].shape
    print(f"SAA  S={S}  N={N}  Wbar={W_minutes}  theta={theta_original}", flush=True)
    MIP = None
    try:
        W_bar = W_minutes / unit
        theta = theta_original / unit
        # Read shared .npy samples directly; u and ksi already use unit = 24.
        u = raw["u"]
        b_show = raw["b"]
        ksi = raw["ksi"]

        # bigM计算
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

        # Three-bit appointment intervals on the same grid as M-ILSM.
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
                # V[i,k]*I[i,k]=0 线性化法
                MIP.addConstr(V[i, k] <= wait_max_V[i][k] * v_1[i, k])
                MIP.addConstr(I[i, k] <= wait_max_I[i][k] * (1 - v_1[i, k]))

                # W[i,k]>=Y[i,k]-(-u[i,k])^{+}
                MIP.addConstr(W[i, k] >= Y[i, k] - max(-u[i][k], 0))

                # Y=min(V,W_bar+(-u_k)^+)约束线性化
                MIP.addConstr(Y[i, k] <= W_bar + max(-u[i][k], 0))
                MIP.addConstr(Y[i, k] <= V[i, k])
                MIP.addConstr(Y[i, k] >= (W_bar + max(-u[i][k], 0)) * t[i, k])
                MIP.addConstr(Y[i, k] >= V[i, k] - wait_max_V[i][k] * t[i, k])
                H = W_bar + max(-u[i][k], 0)
                M_eta = max(0.0, wait_max_V[i][k] - H + eta[i,k])
                MIP.addConstr(V[i, k] <= H - eta[i,k] + M_eta * t[i, k])

            # 加班时间O约束
            MIP.addConstr(O[i] >= (V[i, N - 1] + ksi[i][N - 1] * (1 - t[i, N - 1]) - T + sum(
                D_hat[p]*x[k,p] for p in range(BITS) for k in range(N - 1)) + u[i][N - 1]))

        MIP.Params.TimeLimit = time_limit
        MIP.Params.MIPGap = mip_gap
        MIP.Params.MIPGapAbs = mip_gap_abs
        MIP.Params.LogToConsole = 1
        MIP.Params.OutputFlag = 1
        MIP.optimize()
        return get_schedule(MIP, x, raw, W_minutes, theta_original)
    finally:
        if MIP is not None:
            MIP.dispose()


def main():
    raw = load_data()
    # Reachable states depend on the sample and waiting limit, independently of theta.
    eta = boundary_margins(raw, W_minutes / unit)
    for theta_original in THETAS:
        minutes = run_instance(raw, eta, W_minutes, theta_original, TimeLimit, MIPGap, MIPGapAbs)
        save_schedule(W_minutes, theta_original, minutes)


if __name__ == "__main__":
    main()
