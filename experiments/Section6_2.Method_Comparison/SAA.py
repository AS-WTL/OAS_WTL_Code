# -*- coding: utf-8 -*-
"""
Created on Sat Sep  9 19:12:31 2023

"""
import gurobipy as gp
from gurobipy import GRB
import numpy as np
import time
from utils import (prepare_run, final_result, write_row, ETA,
                   configure_model, alpha, remaining_time,
                   TotalTimeLimitReached, time_limit_result)
S_set = [500,750,1000,1500]
beta = 1  # 医生空闲成本
gamma = 1.5  # 加班成本
decode = 2 ** np.arange(3)[::-1]  # 二进制解码，decode=[4,2,1]

unit = 24
D = 6
trans = unit / D
P = int(decode.sum())
BITS = len(decode)
D_hat = decode/trans
T = 240/unit  # 周期长度


# Section 6.2: currently selected parameter combinations.
method = 'SAA'
TimeLimit = 7200

N_set = [8,10]
W_set = [60,75]
theta_set = [60,75, 90]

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


SLEEP_SECONDS = 30

def run_instance(S, N, W_minutes, theta_original):
    case_start = time.perf_counter()
    raw, row = prepare_run(method, S, N, W_minutes, theta_original, unit, D)
    MIP = None
    try:
        W_bar = W_minutes / unit
        theta = theta_original / unit
        eta = boundary_margins(raw, W_bar, case_start)
        print("W_bar:", W_bar, "theta:", theta, "S:", S, "N:", N)
        # Read shared .npy samples directly; u and ksi already use unit = 24.
        u = raw["u"]
        b_show = raw["b"]  # b is reserved for LP dual multipliers in ILSM
        ksi = raw["ksi"]

        # bigM计算
        wait_max_V = [[0 for k in range(N)] for i in range(S)]
        wait_max_I = [[0 for k in range(N)] for i in range(S)]
        for i in range(S):
            remaining_time(case_start, TimeLimit)
            for k in range(N):
                # wait_max_V[i][k] = k*(max(ksi[i][k] for k in range(N))+max(max(u[i][k],0) for k in range(N)))+(k+1)*max(max(-u[i][k],0) for k in range(N))
                wait_max_V[i][k] = sum(ksi[i][j] + max(u[i][j], 0) for j in range(k)) + sum(
                    max(-u[i][j], 0) for j in range(k + 1))
                wait_max_I[i][k] = max(u[i][0], 0) if k == 0 else P/trans + max(-u[i][k - 1], 0) + max(u[i][k], 0)

        # model
        # record optimal solution
        opt_V = np.zeros((S, N))
        opt_Y = np.zeros((S, N))
        opt_I = np.zeros((S, N))
        opt_W = np.zeros((S, N))
        opt_t = np.zeros((S, N))
        opt_x = np.zeros((N - 1, BITS))
        opt_O = np.zeros(S)
        opt_obj = 0

        time_start = time.perf_counter()
        MIP = gp.Model("MLP")
        configure_model(MIP)

        V = MIP.addVars(S, N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
        Y = MIP.addVars(S, N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
        I = MIP.addVars(S, N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
        W = MIP.addVars(S, N, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
        t = MIP.addVars(S, N, vtype=GRB.BINARY)
        v_1 = MIP.addVars(S, N, vtype=GRB.BINARY)
        #v_2 = MIP.addVars(S, N, vtype=GRB.BINARY)
        O = MIP.addVars(S, lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS)
        x = MIP.addVars(N - 1, BITS, vtype=GRB.BINARY)  # 30分钟

        # x = sum(D_hat[p]*x[k,p] for p in range(2*unit))
        obj = 0
        for i in range(S):
            remaining_time(case_start, TimeLimit)
            for k in range(N):
                obj += b_show[i][k] * (alpha * W[i, k] + theta * t[i, k]) + beta * I[i, k]
            obj += gamma * O[i]
        obj = obj / S

        MIP.setObjective(obj, sense=GRB.MINIMIZE)

        # new constr
        MIP.addConstrs(sum(int(decode[p])*x[k,p] for p in range(BITS)) >= 1 for k in range(N - 1))
        MIP.addConstrs(sum(int(decode[p])*x[k,p] for p in range(BITS)) <= P for k in range(N - 1))
        MIP.addConstrs(
            sum(D_hat[p] * x[0, p] for p in range(BITS)) <= sum(D_hat[p] * x[k, p] for p in range(BITS)) for k in range(1, N - 1))

        MIP.addConstrs(V[i, 0] == max(-u[i][0], 0) for i in range(S))
        MIP.addConstrs(I[i, 0] == max(u[i][0], 0) for i in range(S))
        #MIP.addConstrs(Y[i, 0] == 0 for i in range(S))  # 从max{到达时间，预约时间}时刻到可以接受服务的时间
        MIP.addConstrs(W[i, 0] == 0 for i in range(S))
        MIP.addConstrs(t[i, 0] == 0 for i in range(S))

        for i in range(S):
            remaining_time(case_start, TimeLimit)
            for k in range(1, N):
                tmp = V[i, k - 1] + ksi[i][k - 1] * (1 - t[i, k - 1]) + u[i][k - 1] - u[i][k] - sum(D_hat[p]*x[k-1,p] for p in range(BITS))
                MIP.addConstr(V[i, k] - I[i, k] == tmp)

            for k in range(N):
                # V[i,k]*I[i,k]=0 线性化法
                MIP.addConstr(V[i, k] <= wait_max_V[i][k] * v_1[i, k])
                MIP.addConstr(I[i, k] <= wait_max_I[i][k] * (1 - v_1[i, k]))

                # # Y=max(0,V_k - max{0, -u_k})约束线性化
                # Y[i, k] >= 0
                # Y[i, k] >= V[i, k] - max(-u[i][k], 0)
                # Y[i, k] <= bigM * delta
                # Y[i, k] <= V_k - max{0, -u_k} + (1-delta)*bigM
                # MIP.addConstr(Y[i, k] >= V[i, k] - max(-u[i][k], 0))  # 求解器会让Y>max(0,V_k - max{0, -u_k})
                # MIP.addConstr(Y[i, k] <= wait_max_V[i][k] * v_2[i, k])
                # MIP.addConstr(Y[i, k] <= V[i, k] - max(-u[i][k], 0) + wait_max_V[i][k] * (1 - v_2[i, k]))
                #
                # MIP.addConstr(W[i, k] <= W_bar)
                # MIP.addConstr(W[i, k] <= Y[i, k])
                # MIP.addConstr(W[i, k] >= W_bar * t[i, k])
                # MIP.addConstr(W[i, k] >= Y[i, k] - wait_max_V[i][k] * t[i, k])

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
            # x = sum(D_hat[p]*x[k,p] for p in range(2*unit))
            MIP.addConstr(O[i] >= (V[i, N - 1] + ksi[i][N - 1] * (1 - t[i, N - 1]) - T + sum(
                D_hat[p]*x[k,p] for p in range(BITS) for k in range(N - 1)) + u[i][N - 1]))

        MIP.Params.LogFile = ""  # Solver progress goes to the console only.
        MIP.Params.OutputFlag = 1
        solve_start = time.perf_counter()
        MIP.Params.TimeLimit = remaining_time(case_start, TimeLimit)
        MIP.optimize()
        time_end = time.perf_counter()
        preprocessing_seconds = solve_start - case_start
        solve_seconds = time_end - solve_start
        print(f"Preprocessing seconds: {preprocessing_seconds:.3f}; "
              f"solver seconds: {solve_seconds:.3f}", flush=True)
        print("运行时间：" + str(preprocessing_seconds + solve_seconds) + "秒")
        record = final_result(MIP, x, D_hat, N, unit, row,
                              preprocessing_seconds, solve_seconds, raw, encoding="binary3")
    except TotalTimeLimitReached:
        write_row(time_limit_result(row, case_start))
    except Exception:
        write_row(dict(row, status="ERROR", runtime_seconds=time.perf_counter() - case_start,
                       objective_value=None, gap_percent=None))
        raise
    else:
        write_row(record)
    finally:
        if MIP is not None:
            MIP.dispose()


if __name__ == '__main__':
    instances = [(S, N, W, theta) for S in S_set for W in W_set
                 for N in N_set for theta in theta_set]
    for j, (S, N, W_minutes, theta_original) in enumerate(instances):
        print(f"\n=== {method}: S={S}, N={N}, W_bar={W_minutes}, theta={theta_original} ===", flush=True)
        run_instance(S, N, W_minutes, theta_original)
        if j+1 < len(instances):
            time.sleep(SLEEP_SECONDS)
