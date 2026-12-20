"""Numerical settings and original E.4 recursive evaluation, reused in E.5."""
import numpy as np
from settings import ALPHA

ETA = 1e-5  # scaled time units; 0.00024 minutes when unit=24
ROUND_OFF = 1e-12
alpha = ALPHA  # shared by M-ILSM and recursive evaluation

def reaches_limit(wait, limit):
    # Only compensate for floating-point roundoff at mathematical equality.
    # ETA is NOT used as a diversion threshold in the physical recursion.
    return np.asarray(wait) >= limit - ROUND_OFF

def configure_model(model):
    # Tighter than ETA, to prevent numerical acceptance of the wrong binary
    # branch at the threshold. Do not change the objective or algorithm.
    model.Params.OutputFlag = 0
    model.Params.FeasibilityTol = 1e-9
    model.Params.IntFeasTol = 1e-9

def SP_deduce(raw, intervals, row, unit):
    # Original timeline recurrence, with revised no-show cost mask.
    u, ksi, b_show = (raw[name] for name in ('u', 'ksi', 'b'))
    S, N = u.shape
    V = np.zeros((S, N)); I = np.zeros_like(V); W = np.zeros_like(V); t = np.zeros_like(V)
    for k in range(N):
        if k == 0:
            V[:, k] = np.maximum(-u[:, k], 0)
            I[:, k] = np.maximum(u[:, k], 0)
        else:
            tmp = V[:, k-1] + ksi[:, k-1]*(1-t[:, k-1]) + u[:, k-1] - u[:, k] - intervals[k-1]
            V[:, k] = np.maximum(tmp, 0)
            I[:, k] = np.maximum(-tmp, 0)
        Y = np.maximum(V[:, k] - np.maximum(-u[:, k], 0), 0)
        t[:, k] = reaches_limit(Y, row['W_bar_minutes']/unit)
        W[:, k] = np.minimum(Y, row['W_bar_minutes']/unit)
    O = np.maximum(V[:, -1] + ksi[:, -1]*(1-t[:, -1]) - 240/unit + sum(intervals) + u[:, -1], 0)
    return (np.sum(b_show*(alpha*W + row['theta']/unit*t) + I, axis=1) + 1.5*O)*unit, W, I, O, t
