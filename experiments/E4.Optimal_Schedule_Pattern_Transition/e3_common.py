# -*- coding: utf-8 -*-
"""Shared Appendix E.3 inputs, numerical settings and schedule output."""
import csv
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CSV_PATH = ROOT / "results" / "schedules.csv"
FIELDS = ("Wbar", "theta", "schedule_minutes")

# The sample is in 24-minute units. The input and output parameters are in minutes.
S = 1000
N = 10
alpha, beta, gamma = 0.1, 1.0, 1.5
unit = 24
D = 6
T = 240 / unit
trans = unit / D
decode = 2 ** np.arange(3)[::-1]  # [4, 2, 1]
BITS = len(decode)
P = int(decode.sum())  # one through seven grid steps
D_hat = decode / trans
ETA = 1e-5
ROUND_OFF = 1e-12


def reaches_limit(wait, limit):
    """Treat equality as diversion. Only compensate for arithmetic roundoff."""
    return np.asarray(wait) >= limit - ROUND_OFF


def configure_model(model):
    model.Params.OutputFlag = 0
    model.Params.LogFile = ""
    model.Params.FeasibilityTol = 1e-9
    model.Params.IntFeasTol = 1e-9



def load_data():
    """Use the same original sample for every WTL; never regenerate it here."""
    config_path = DATA_DIR / 'data_config.json'
    config = json.loads(config_path.read_text(encoding='utf-8')) if config_path.exists() else {}
    if 'raw_unit_minutes' in config and config['raw_unit_minutes'] != unit:
        raise ValueError('Data time unit does not match unit=24.')
    raw = {}
    for name in ('u', 'ksi', 'b'):
        path = DATA_DIR / (name + '.npy')
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run generate_data.py once if you need a new sample.")
        raw[name] = np.load(path, allow_pickle=False)[:S, :N]
    if any(a.shape != (S, N) or not np.isfinite(a).all() for a in raw.values()):
        raise ValueError('Invalid sample dimensions or nonfinite values.')
    if not np.isin(raw['b'], [0, 1]).all() or np.any(raw['ksi'] < 0):
        raise ValueError('Invalid show-up indicators or service durations.')
    no_show = raw['b'] == 0
    if np.any(raw['ksi'][no_show] != 0) or not np.allclose(
            raw['u'][no_show], float(format(10 / unit, '.4g')), rtol=0, atol=1e-12):
        raise ValueError('No-show patients must have zero service and ghost arrival at the grace limit.')
    return raw


def boundary_margins(raw, Wbar):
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


def recursive_objective(raw, intervals, W_minutes, theta_original):
    """Check the incumbent against the original recursion in unscaled units."""
    u, ksi, show = (raw[name] for name in ('u', 'ksi', 'b'))
    limit, penalty = W_minutes / unit, theta_original / unit
    v = np.maximum(-u[:, 0], 0.0)
    costs = beta * np.maximum(u[:, 0], 0.0)
    service = ksi[:, 0]  # The first patient always has zero chargeable waiting.
    for k, interval in enumerate(intervals, start=1):
        delta = v + service + u[:, k-1] - u[:, k] - interval
        v = np.maximum(delta, 0.0)
        idle = np.maximum(-delta, 0.0)
        wait = np.maximum(v - np.maximum(-u[:, k], 0.0), 0.0)
        diverted = reaches_limit(wait, limit)
        service = ksi[:, k] * (1 - diverted)
        costs += show[:, k] * (alpha * np.minimum(wait, limit) + penalty * diverted) + beta * idle
    overtime = np.maximum(v + service - T + sum(intervals) + u[:, -1], 0.0)
    return float(np.mean((costs + gamma * overtime) * unit))


def get_schedule(model, decision, raw, W_minutes, theta_original):
    """Read the best feasible schedule and check its 3-bit encoding and cost."""
    if model.SolCount == 0:
        print(f"No incumbent for Wbar={W_minutes}, theta={theta_original}, "
              f"status={model.Status}. No CSV row written.", flush=True)
        return None

    n = raw['u'].shape[1]
    values = np.array([[decision[k, p].X for p in range(BITS)] for k in range(n - 1)])
    bits = np.rint(values)
    if not np.isin(bits, [0, 1]).all() or np.any(np.abs(values - bits) > 1e-5):
        raise RuntimeError("Invalid binary incumbent.")
    steps = bits.astype(int) @ decode
    if np.any((steps < 1) | (steps > P)) or np.any(steps[0] > steps[1:]):
        raise RuntimeError("Invalid appointment intervals.")
    obj = float(model.ObjVal) * unit
    audit = recursive_objective(raw, steps / trans, W_minutes, theta_original)
    if not (math.isfinite(obj) and math.isfinite(audit)):
        raise RuntimeError("Nonfinite cost for the returned schedule.")
    if not math.isclose(audit, obj, rel_tol=1e-6, abs_tol=1e-4):
        if audit > obj:
            raise RuntimeError(f"Incumbent objective {obj:.10g} underestimates recursive cost {audit:.10g}.")
        print(f"Warning: incumbent objective {obj:.10g} exceeds recursive cost {audit:.10g}.")
    print(f"Status={model.Status}, gap={model.MIPGap:.6%}", flush=True)
    return (steps * D).tolist()


@contextmanager
def locked_csv(path):
    """Serialize concurrent appends on the CSV itself, including header creation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8", newline="") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def save_schedule(W_minutes, theta_original, minutes):
    """Append one feasible schedule as a single JSON array in the third field."""
    if minutes is None:
        return
    with locked_csv(CSV_PATH) as stream:
        first = next(csv.reader(stream), None)
        if first is not None:
            if first:
                first[0] = first[0].lstrip("\ufeff")
            if tuple(first) != FIELDS:
                raise ValueError(f"Unexpected header in {CSV_PATH}. The file has been left unchanged.")
        stream.seek(0, os.SEEK_END)
        writer = csv.writer(stream)
        if first is None:
            writer.writerow(FIELDS)
        writer.writerow([W_minutes, theta_original, json.dumps(minutes)])
    print(f"Saved Wbar={W_minutes}, theta={theta_original}, schedule_minutes={minutes} to {CSV_PATH}",
          flush=True)
