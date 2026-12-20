"""Common data loading, numerical settings and result saving."""
import csv
import json
import math
import os
import time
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

PERFORMANCE_FIELDS = ['S', 'N', 'Wbar', 'theta', 'method', 'objective_value',
                      'runtime_seconds', 'gap_percent', 'status']
TIME_CAP = 7200
STATUS = {1:"LOADED",2:"OPTIMAL",3:"INFEASIBLE",4:"INF_OR_UNBD",5:"UNBOUNDED",6:"CUTOFF",7:"ITERATION_LIMIT",8:"NODE_LIMIT",9:"TIME_LIMIT",10:"SOLUTION_LIMIT",11:"INTERRUPTED",12:"NUMERIC",13:"SUBOPTIMAL",14:"INPROGRESS",15:"USER_OBJ_LIMIT",16:"WORK_LIMIT",17:"MEM_LIMIT"}


class TotalTimeLimitReached(Exception):
    """The shared wall-clock budget for this instance has expired."""


def remaining_time(case_start, time_limit, local_limit=None):
    """Remaining seconds of the single preprocessing + solve budget."""
    seconds = time_limit - (time.perf_counter() - case_start)
    if seconds <= 0:
        raise TotalTimeLimitReached()
    return seconds if local_limit is None else min(seconds, local_limit)


def time_limit_result(row, case_start):
    """No verified main-solver incumbent is available at the deadline."""
    return dict(row, status="TIME_LIMIT",
                runtime_seconds=time.perf_counter() - case_start,
                objective_value=None, gap_percent=None)


def interrupted_mipsol_result(record, safe_bound):
    """Use the bound before interrupting an unfinished MIPSOL callback.

    The incumbent has already passed final_result's full-sample audit.
    Do not use a possibly affected post-interruption MIPGap.
    """
    record["status"] = "TIME_LIMIT"
    obj = record["objective_value"]
    record["gap_percent"] = None
    if obj is not None and math.isfinite(float(safe_bound)) and abs(float(safe_bound)) < 1e100:
        if safe_bound <= obj + 1e-8:
            if abs(obj) > 0:
                record["gap_percent"] = max(0.0, (obj - safe_bound) / abs(obj)) * 100
            elif abs(safe_bound) <= 1e-8:
                record["gap_percent"] = 0.0
    return record


def prepare_run(method, S, N, W, theta, unit, D, S_master=None):
    """Load the common samples, without creating an instance folder."""
    # Reject an incompatible legacy header before starting an expensive solve.
    if summary_path().is_file():
        with locked_summary(summary_path()):
            pass
    data_dir = ROOT / 'data'
    config_path = data_dir / 'data_config.json'
    if config_path.exists() and json.loads(config_path.read_text())['raw_unit_minutes'] != unit:
        raise ValueError('Sample time unit does not match the model.')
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
    return raw, dict(S=S, N=N, Wbar=W, theta=theta, method=method)


def summary_path():
    return ROOT / 'results' / 'performance_comparison.csv'

@contextmanager
def locked_summary(path):
    """Lock the CSV itself, including header creation. No separate lock file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+', encoding='utf-8', newline='') as stream:
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            stream.seek(0)
            header = next(csv.reader(stream), None)
            if header:
                header[0] = header[0].lstrip('\ufeff')
            if header is not None and header != PERFORMANCE_FIELDS:
                raise ValueError(f'CSV header mismatch in {path}. Back up or rename the old CSV first.')
            stream.seek(0, os.SEEK_END)
            yield stream
            stream.flush()
        finally:
            if os.name == 'nt':
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def write_row(record):
    """Append a single completed run, keeping the existing reporting time cap."""
    seconds = min(TIME_CAP, float(record['runtime_seconds']))
    with locked_summary(summary_path()) as stream:
        writer = csv.DictWriter(stream, fieldnames=PERFORMANCE_FIELDS)
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(dict(record, runtime_seconds=seconds))
    print(f'{record["status"]}: objective_value={record["objective_value"]}, '
          f'gap_percent={record["gap_percent"]}, '
          f'actual_seconds={record["runtime_seconds"]:.3f}, '
          f'recorded_seconds={seconds:.3f}', flush=True)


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


def final_result(model, decision, D_hat, N, unit, row,
                 preprocessing_seconds, solve_seconds, raw, encoding="onehot"):
    """Read the final solver incumbent in the same units as Gurobi Best objective."""
    status, count = int(model.Status), int(model.SolCount)
    obj = model_attr(model, 'ObjVal') if count else None
    gap = model_attr(model, 'MIPGap') if count else None
    if count:
        if obj is None:
            raise RuntimeError('Solver reports an incumbent but its objective is unavailable.')
        opt_binary = np.array([[decision[k, p].X for p in range(len(D_hat))]
                               for k in range(N - 1)])
        opt_binary = np.rint(opt_binary)
        if not np.isin(opt_binary, [0, 1]).all():
            raise RuntimeError('Invalid binary incumbent.')
        if encoding == 'onehot':
            if not np.all(opt_binary.sum(axis=1) == 1):
                raise RuntimeError('Invalid incumbent interval selection.')
        elif encoding == 'binary3':
            if len(D_hat) != 3 or not np.all(opt_binary.sum(axis=1) >= 1):
                raise RuntimeError('Invalid three-bit incumbent.')
        else:
            raise ValueError('Unknown encoding.')
        opt_y = opt_binary @ np.asarray(D_hat)
        if encoding == 'binary3' and np.any(opt_y[0] > opt_y + 1e-10):
            raise RuntimeError('Incumbent violates x1 <= xk.')
        # Preserve the original recursive audit, but keep it in memory only.
        audit = float(np.mean(recursive_costs(raw, opt_y, row, unit)))
        if not math.isclose(audit, obj * unit, rel_tol=1e-6, abs_tol=1e-4):
            raise RuntimeError(f'Incumbent objective {obj * unit:.10g} differs from '
                               f'recursive schedule cost {audit:.10g}. Check model consistency.')
    # Only the in-memory audit uses the original time units. CSV retains ObjVal.
    return dict(row, objective_value=obj,
                runtime_seconds=preprocessing_seconds + solve_seconds,
                gap_percent=None if gap is None else gap * 100,
                status=STATUS.get(status, str(status)))


def recursive_costs(raw, intervals, row, unit):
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
        t[:, k] = reaches_limit(Y, row['Wbar']/unit)
        W[:, k] = np.minimum(Y, row['Wbar']/unit)
    O = np.maximum(V[:, -1] + ksi[:, -1]*(1-t[:, -1]) - 240/unit + sum(intervals) + u[:, -1], 0)
    return (np.sum(b_show*(alpha*W + row['theta']/unit*t) + I, axis=1) + 1.5*O)*unit
