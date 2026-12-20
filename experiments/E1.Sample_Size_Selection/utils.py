"""Physical cost recurrence and statistical confidence intervals."""
import numpy as np
from scipy.stats import t as student_t

ETA = 1e-5
ROUND_OFF = 1e-12
alpha = 0.1
beta = 1.0
gamma = 1.5

def configure_model(model):
    model.Params.OutputFlag = 0
    model.Params.FeasibilityTol = 1e-9
    model.Params.IntFeasTol = 1e-9
    model.Params.MIPGap = 0.0
    model.Params.MIPGapAbs = 0.0


def recursive_costs(raw, intervals, row, unit):
    """Cost for each scenario, in original (unscaled) objective units."""
    u, ksi, b_show = (raw[name] for name in ('u', 'ksi', 'b'))
    S, N = u.shape
    intervals = np.asarray(intervals)
    if intervals.shape != (N-1,):
        raise ValueError('Wrong number of appointment intervals.')
    V = np.zeros((S, N))
    I = np.zeros_like(V)
    W = np.zeros_like(V)
    t = np.zeros_like(V)
    for k in range(N):
        if k == 0:
            V[:, k] = np.maximum(-u[:, k], 0)
            I[:, k] = np.maximum(u[:, k], 0)
        else:
            tmp = (V[:, k-1] + ksi[:, k-1]*(1-t[:, k-1])
                   + u[:, k-1] - u[:, k] - intervals[k-1])
            V[:, k] = np.maximum(tmp, 0)
            I[:, k] = np.maximum(-tmp, 0)
        Y = np.maximum(V[:, k] - np.maximum(-u[:, k], 0), 0)
        t[:, k] = Y >= row['W_bar_minutes']/unit - ROUND_OFF
        W[:, k] = np.minimum(Y, row['W_bar_minutes']/unit)
    O = np.maximum(V[:, -1] + ksi[:, -1]*(1-t[:, -1])
                   - 240/unit + np.sum(intervals) + u[:, -1], 0)
    return (np.sum(b_show*(alpha*W + row['theta']/unit*t)
                   + beta*I, axis=1) + gamma*O)*unit


def summary(S, lower, upper):
    """Summarize independent replication means, not individual scenarios."""
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if lower.shape != upper.shape or lower.ndim != 1 or len(lower) < 2:
        raise ValueError('At least two paired replications are required.')
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise ValueError('Non-finite replication cost.')
    M = len(lower)
    critical = student_t.ppf(0.975, df=M-1)
    LB, UB = float(lower.mean()), float(upper.mean())
    if UB <= 0:
        raise ValueError('Positive UB required for relative gap.')
    h_L = float(critical*np.std(lower, ddof=1)/np.sqrt(M))
    h_U = float(critical*np.std(upper, ddof=1)/np.sqrt(M))
    return dict(S=S, LB=LB, CI_LB='[{:.10f}, {:.10f}]'.format(LB-h_L, LB+h_L),
                UB=UB, CI_UB='[{:.10f}, {:.10f}]'.format(UB-h_U, UB+h_U),
                G_M=100*(UB-LB)/UB)
