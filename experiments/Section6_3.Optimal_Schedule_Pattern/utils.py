"""Shared data loading and schedule-only CSV output for Section 6.3."""
import csv
import json
import math
import io
import os
from contextlib import contextmanager
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
ETA = 1e-5  # scaled time units; 0.00024 minutes when unit=24
ROUND_OFF = 1e-12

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

alpha = 0.1

def prepare_run(method, S, N, W, theta, unit, D, S_master=None):
    """Read common samples without creating any result folders or files."""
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
    row = dict(method=method, S=S, N=N, W_bar_minutes=W, theta=theta)
    return raw, row


RESULT_CSV = ROOT / 'results' / 'schedules.csv'
CSV_FIELDS = ['method', 'S', 'N', 'W_bar_minutes', 'theta', 'schedule_minutes']


@contextmanager
def locked_csv(path):
    """Lock the CSV itself so independent PyCharm processes can append safely."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as f:
        if os.name == 'nt':
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield f
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                yield f
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def save_schedule(model, decision, D_hat, N, unit, row):
    """Append the best available incumbent, with no objective/gap/log output.

    D_hat contains the three binary weights [4, 2, 1] in scaled time units.
    SolCount must be positive before any decision.X value is accessed.
    """
    if int(model.SolCount) <= 0:
        print(f'{row["method"]}: No feasible schedule available.', flush=True)
        return None

    binary = np.array([[decision[k,p].X for p in range(len(D_hat))]
                       for k in range(N-1)])
    minutes = np.round((np.rint(binary) @ np.asarray(D_hat)) * unit, 10)
    schedule = [int(v) if float(v).is_integer() else float(v) for v in minutes]
    record = dict(row)
    if math.isinf(record['W_bar_minutes']):
        record['W_bar_minutes'] = 'NWTL'
    record['schedule_minutes'] = json.dumps(schedule, ensure_ascii=False)

    with locked_csv(RESULT_CSV) as f:
        f.seek(0, os.SEEK_END)
        empty = f.tell() == 0
        buf = io.StringIO(newline='')
        writer = csv.DictWriter(buf, fieldnames=CSV_FIELDS, lineterminator='\n')
        if empty:
            writer.writeheader()
        writer.writerow(record)
        f.write(buf.getvalue().encode('utf-8'))
        f.flush()

    print(f'{row["method"]}: {schedule}', flush=True)
    return schedule
