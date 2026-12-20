# -*- coding: utf-8 -*-
"""Section 6.4 clinic inputs, boundary handling and output, based on Appendix E.3."""
import csv
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CSV_PATH = ROOT / "results" / "clinic_schedules.csv"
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
# Keep the original 1e-10 data precision and represent 50/24, 70/24 and 80/24 exactly.
TIME_SCALE = 3 * 10**10


def integer_time(a):
    ticks = np.rint(np.asarray(a) * TIME_SCALE).astype(np.int64)
    if np.max(np.abs(ticks / TIME_SCALE - a)) > ROUND_OFF:
        raise ValueError("Input precision exceeds the integer time grid.")
    return ticks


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
    raw = {}
    for name in ('u', 'ksi', 'b'):
        path = DATA_DIR / (name + '.npy')
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run generate_data.py once if you need a new sample.")
        raw[name] = np.load(path, allow_pickle=False)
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
    Compute reachable waits for all allowed grid steps using integer times.
    Bound each margin by the nearest reachable state below the waiting limit.
    """
    scale = TIME_SCALE
    u, service = raw['u'], raw['ksi']
    U, A = integer_time(u), integer_time(service)
    w = int(integer_time(Wbar))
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


def get_schedule(model, decision, raw, W_minutes, theta_original):
    """Decode the optimal schedule in minutes."""
    from gurobipy import GRB
    if model.Status != GRB.OPTIMAL or model.SolCount == 0:
        print(f"No proven optimum for Wbar={W_minutes}, theta={theta_original}, "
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
    print(f"Status={model.Status}, gap={model.MIPGap:.6%}", flush=True)
    return (steps * D).tolist()


def check_minutes(minutes):
    """Check a single nine-interval schedule in original minute units."""
    if (not isinstance(minutes, list) or len(minutes) != N-1
            or any(type(v) is not int or v % D or not D <= v <= P*D for v in minutes)
            or min(minutes) != minutes[0]):
        raise ValueError(f"Invalid schedule in minutes: {minutes!r}")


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
    """Append one optimal schedule, retaining all rows from previous runs."""
    check_minutes(minutes)
    with locked_csv(CSV_PATH) as stream:
        header = next(csv.reader(stream), None)
        if header is not None:
            if header:
                header[0] = header[0].lstrip("\ufeff")
            if tuple(header) != FIELDS:
                raise ValueError(f"Unexpected header in {CSV_PATH}. The file has been left unchanged.")
        stream.seek(0, os.SEEK_END)
        writer = csv.writer(stream)
        if header is None:
            writer.writerow(FIELDS)
        writer.writerow([W_minutes, theta_original, str(minutes)])
    print(f"已保存 Wbar={W_minutes}, theta={theta_original}, schedule_minutes={minutes}", flush=True)
