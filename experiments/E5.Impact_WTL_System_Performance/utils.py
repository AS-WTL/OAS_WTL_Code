"""Common data loading, numerical settings and result saving."""
import csv
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
ETA = 1e-5  # scaled time units; 0.00024 minutes when unit=24
ROUND_OFF = 1e-12
alpha = 0.1  # fixed unit waiting cost, shared by SAA and recursive evaluation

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

# Exactly one result file for the fixed instance.
FIELDS = ['theta', 'Wbar', 'schedule_minutes', 'objective_value', 'Total_Cost(objective_value_unscaled)', 'avg_WaitTime', 'avg_IdleTime', 'avg_Overtime', 'avg_Diversion_rate']
TIME_CAP = 7200.0
def prepare_run(method, S, N, W, theta, unit, D, S_master=None):
    """Read all instances from the shared data directory for Appendix E.4."""
    data_dir = ROOT / 'data'
    config_path = data_dir / 'data_config.json'
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding='utf-8'))
        if config['raw_unit_minutes'] != unit:
            raise ValueError('Sample time unit does not match the model.')
        print(f"Data seed={config.get('seed', 'unknown')}  alpha={alpha}", flush=True)
    if S < 1 or N < 2:
        raise ValueError('Require S >= 1 and N >= 2.')
    if S_master is not None and not 1 <= S_master <= S - 50:
        raise ValueError('M-ILSM requires at least 50 non-master scenarios.')
    raw = {name: np.load(data_dir / f'{name}.npy')[:S, :N]
           for name in ('u', 'ksi', 'b')}
    if any(a.shape != (S, N) or not np.isfinite(a).all() for a in raw.values()):
        raise ValueError('Invalid sample dimensions or nonfinite values.')
    if not np.isin(raw['b'], [0, 1]).all():
        raise ValueError('b must contain only 0 and 1.')
    no_show = raw['b'] == 0
    if np.any(raw['ksi'][no_show] != 0) or not np.allclose(
        raw['u'][no_show], float(format(10/unit, '.4g')), rtol=0, atol=1e-12):
        raise ValueError('Invalid no-show samples.')
    if np.any(raw['ksi'] < 0):
        raise ValueError('Invalid negative service durations.')
    case_dir = ROOT / 'results'
    case_dir.mkdir(parents=True, exist_ok=True)
    row = dict(method=method, S=S, N=N, W_bar_minutes=W, theta=theta)
    return case_dir, raw, row


@contextmanager
def csv_lock(path):
    """Lock the CSV itself; no extra lock/log files. Supports Windows/POSIX."""
    with path.open('a+', encoding='utf-8', newline='') as f:
        f.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield f
        finally:
            f.flush()
            f.seek(0)
            if os.name == 'nt':
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def write_row(case_dir, row):
    """Append the nine requested fields only when a feasible solution exists."""
    if 'objective_value' not in row:
        return
    record = {key: row.get(key) for key in FIELDS}
    with csv_lock(case_dir / 'performance.csv') as f:
        first = next(csv.reader(f), None)
        if first is not None and first != FIELDS:
            raise ValueError('Existing CSV has a different header. Back up/rename it first.')
        f.seek(0, os.SEEK_END)
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if first is None:
            writer.writeheader()
        writer.writerow(record)


def model_attr(model, name):
    try:
        val = getattr(model, name)
        return val if math.isfinite(float(val)) and abs(float(val)) < 1e100 else None
    except (AttributeError, ValueError, TypeError, OverflowError):
        return None
    except Exception as exc:
        # Gurobi attributes may be unavailable for a particular termination status.
        if exc.__class__.__name__ == 'GurobiError':
            return None
        raise


def save_result(model, decision, D_hat, N, unit, case_dir, row,
                preprocessing_seconds, solve_seconds, raw, encoding="binary3"):
    """Save actual incumbent objective and gap, not an unverified optimum."""
    count = int(model.SolCount)
    obj = model_attr(model, 'ObjVal') if count else None
    gap = model_attr(model, 'MIPGap') if count else None
    if count:
        if obj is None:
            raise RuntimeError('Solver reports an incumbent but objective is unavailable.')
        bits = np.rint([[decision[k,p].X for p in range(3)] for k in range(N-1)])
        if len(D_hat) != 3 or not np.isin(bits, [0,1]).all() or np.any(bits.sum(axis=1) < 1):
            raise RuntimeError('Invalid three-bit incumbent.')
        opt_y = bits @ np.asarray(D_hat)
        if np.any(opt_y[0] > opt_y + 1e-10):
            raise RuntimeError('Incumbent violates x1 <= xk.')
        q, W, I, O, t = SP_deduce(raw, opt_y, row, unit)
        audit = float(q.mean())
        if audit > obj*unit + max(1e-4, abs(obj*unit)*1e-6):
            raise RuntimeError('Solver objective underestimates recursive cost.')
        row.update(theta=row['theta'] if np.isfinite(row['W_bar_minutes']) else 'NWTL',
                   Wbar=row['W_bar_minutes'] if np.isfinite(row['W_bar_minutes']) else 'NWTL',
                   schedule_minutes=json.dumps(np.rint(opt_y*unit).astype(int).tolist()),
                   objective_value=obj, **{'Total_Cost(objective_value_unscaled)':obj*unit},
                   avg_WaitTime=float(W.mean()*unit), avg_IdleTime=float(I.mean()*unit),
                   avg_Overtime=float(O.mean()*unit), avg_Diversion_rate=float(t.mean()*100))
        print(f'Recursive unscaled cost: {audit:.10f}', flush=True)
    row.update(objective_scaled=obj, objective_unscaled=None if obj is None else obj*unit,
               gap_percent=None if gap is None else 100*gap,
               total_seconds=preprocessing_seconds+solve_seconds)
    write_row(case_dir,row)
    print(f'Solver status={model.Status}; objective_scaled={obj}, objective_unscaled={row["objective_unscaled"]}, gap_percent={row["gap_percent"]}, recorded_seconds={min(TIME_CAP,row["total_seconds"]):.3f}',flush=True)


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
