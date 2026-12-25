"""Shared configuration, deadline, input validation and final result output."""
import argparse
import csv
import json
import math
import time
import os
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from experiment_config import (ROOT, CASES, BASE, UNIT, D, T, W, THETA, ALPHA, BETA, GAMMA,
                               DEFAULT_S, DEFAULT_N, DEFAULT_TIME_LIMIT, DEFAULT_GAP, K, EPSILON)
ETA = 1e-5
ROUND_OFF = 1e-12
AUDIT_TOL = 1e-4  # original cost units, not scaled time
STATUS = {1:'LOADED',2:'OPTIMAL',3:'INFEASIBLE',4:'INF_OR_UNBD',5:'UNBOUNDED',6:'CUTOFF',7:'ITERATION_LIMIT',8:'NODE_LIMIT',9:'TIME_LIMIT',10:'SOLUTION_LIMIT',11:'INTERRUPTED',12:'NUMERIC',13:'SUBOPTIMAL',14:'INPROGRESS',15:'USER_OBJ_LIMIT',16:'WORK_LIMIT',17:'MEM_LIMIT'}
FIELDS = ['case_id','varied_parameter','parameter_value', *BASE,
          'data_seed','S','N','W_bar_minutes','theta','alpha','beta','gamma','T_minutes',
          'u_lower','ksi_lower','ksi_upper','unit_minutes','D_minutes',
          'method','S_master','K','epsilon','time_limit_seconds','target_mip_gap',
          'threads','solver_seed','total_seconds','mip_gap_percent']


class BudgetExceeded(RuntimeError):
    pass


def parse_solver_args():
    p = argparse.ArgumentParser()
    p.add_argument('--case', choices=CASES, default='baseline')
    p.add_argument('--data-dir', type=Path, default=ROOT/'data')
    p.add_argument('--results-dir', type=Path, default=ROOT / 'results')
    p.add_argument('--scenarios', type=int, default=DEFAULT_S)
    p.add_argument('--patients', type=int, default=DEFAULT_N)
    p.add_argument('--alpha', type=float, default=ALPHA)
    p.add_argument('--time-limit', type=float, default=DEFAULT_TIME_LIMIT, help='Total algorithm seconds; 0 = unlimited')
    p.add_argument('--mip-gap', type=float, choices=[0.0], default=DEFAULT_GAP, help='Fixed relative main problem gap: 0.0')
    p.add_argument('--threads', type=int, default=0, help='0 = Gurobi automatic')
    p.add_argument('--solver-seed', type=int, default=0)
    a = p.parse_args()
    if a.scenarios < 1 or a.patients < 2 or a.alpha <= 0 or not math.isfinite(a.alpha) or not math.isfinite(a.time_limit) or a.time_limit < 0 or not 0 <= a.mip_gap < 1 or a.threads < 0 or a.solver_seed < 0:
        p.error('Invalid solver arguments')
    return a


def reaches_limit(wait, limit):
    return np.asarray(wait) >= limit - ROUND_OFF


def configure_model(model, args):
    model.Params.OutputFlag = 0
    model.Params.FeasibilityTol = 1e-9
    model.Params.IntFeasTol = 1e-9
    model.Params.Threads = args.threads
    model.Params.Seed = args.solver_seed


def remaining_time(start, limit):
    if limit == 0:
        return float('inf')
    remaining = limit - (time.perf_counter() - start)
    if remaining <= 0:
        raise BudgetExceeded('Total time budget exhausted')
    return remaining


def set_budget(model, start, limit):
    from gurobipy import GRB
    remaining = remaining_time(start, limit)
    model.Params.TimeLimit = GRB.INFINITY if math.isinf(remaining) else remaining


def set_main_params(model, args, case_dir):
    model.Params.OutputFlag = 1
    model.Params.MIPGap = 0.0
    model.Params.MIPGapAbs = 0.0
    model.Params.LogToConsole = 1
    model.Params.LogFile = ''


def prepare_run(method, S, N, W, theta, unit, D, args, S_master=None):
    data_dir = args.data_dir.resolve()/args.case
    meta = json.loads((data_dir/'data_config.json').read_text(encoding='utf-8'))
    params = CASES[args.case]
    if meta['case_id'] != args.case or any(meta[k] != v for k,v in params.items()) or meta['raw_unit_minutes'] != unit:
        raise ValueError('Data configuration does not match the requested case')
    if (meta['S'],meta['N']) != (S,N):
        raise ValueError('Data dimensions must match --scenarios and --patients exactly')
    if S_master is not None and not 1 <= S_master <= S-50:
        raise ValueError('M-ILSM requires at least 50 non-master scenarios')
    raw = {name: np.load(data_dir/f'{name}.npy', allow_pickle=False) for name in ('u','ksi','b')}
    if any(a.shape != (S,N) or not np.isfinite(a).all() for a in raw.values()):
        raise ValueError('Invalid sample shape or values')
    if not np.isin(raw['b'], [0,1]).all() or np.any(raw['ksi'] < 0):
        raise ValueError('Invalid service times or show-up indicators')
    ns = raw['b'] == 0
    if np.any(raw['ksi'][ns] != 0) or not np.allclose(raw['u'][ns], float(format(params['u_upper']/unit,'.4g')), rtol=0, atol=1e-12):
        raise ValueError('Invalid no-show samples for this grace-period setting')
    case_dir = args.results_dir.resolve()
    case_dir.mkdir(parents=True, exist_ok=True)
    changed = next((k for k,v in params.items() if v != BASE[k]), 'baseline')
    row = dict(case_id=args.case, varied_parameter=changed, parameter_value=params.get(changed), **params,
               method=method, data_seed=meta['seed'], S=S,N=N,S_master=S_master,
               W_bar_minutes=W,theta=theta,alpha=args.alpha,beta=BETA,gamma=GAMMA,T_minutes=T,
               u_lower=meta['u_lower'],ksi_lower=meta['ksi_lower'],ksi_upper=meta['ksi_upper'],
               K=K if S_master is not None else None,epsilon=EPSILON if S_master is not None else None,
               unit_minutes=unit,D_minutes=D,eta_scaled=ETA,
               time_limit_seconds=args.time_limit,target_mip_gap=args.mip_gap,threads=args.threads,solver_seed=args.solver_seed)
    return case_dir,raw,row


@contextmanager
def locked_csv(path):
    # Lock the CSV itself (no additional lock or log file). Windows and POSIX.
    with path.open('a+', newline='', encoding='utf-8') as f:
        f.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield f
            f.flush()
            os.fsync(f.fileno())
        finally:
            if os.name == 'nt':
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def write_row(case_dir, row):
    path = case_dir / 'comparison_results.csv'
    record = {k: row.get(k) for k in FIELDS}
    elapsed = record['total_seconds']
    record['total_seconds'] = None if elapsed is None else round(min(7200.0, max(0.0, float(elapsed))), 6)
    with locked_csv(path) as f:
        f.seek(0)
        header = next(csv.reader(f), None)
        if header is not None and header != FIELDS:
            raise ValueError('Existing CSV has an incompatible header; use a fresh results directory.')
        f.seek(0, os.SEEK_END)
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if header is None:
            w.writeheader()
        w.writerow(record)
    print(f"{row['method']} / {row['case_id']}: time={record['total_seconds']} s, gap(%)={record['mip_gap_percent']}", flush=True)


def model_attr(model,name):
    try:
        val=getattr(model,name)
        return val if math.isfinite(float(val)) and abs(float(val))<1e100 else None
    except (AttributeError, ValueError, TypeError, OverflowError):
        return None
    except Exception as exc:
        if exc.__class__.__name__=='GurobiError': return None
        raise


def recursive_costs(raw, intervals, row, unit):
    u,ksi,b_show=(raw[n] for n in ('u','ksi','b'))
    S,N=u.shape
    V=np.zeros((S,N)); I=np.zeros_like(V); W=np.zeros_like(V); t=np.zeros_like(V)
    for k in range(N):
        if k==0:
            V[:,k]=np.maximum(-u[:,k],0); I[:,k]=np.maximum(u[:,k],0)
        else:
            tmp=V[:,k-1]+ksi[:,k-1]*(1-t[:,k-1])+u[:,k-1]-u[:,k]-intervals[k-1]
            V[:,k]=np.maximum(tmp,0); I[:,k]=np.maximum(-tmp,0)
        Y=np.maximum(V[:,k]-np.maximum(-u[:,k],0),0)
        t[:,k]=reaches_limit(Y,row['W_bar_minutes']/unit)
        W[:,k]=np.minimum(Y,row['W_bar_minutes']/unit)
    O=np.maximum(V[:,-1]+ksi[:,-1]*(1-t[:,-1])-T/unit+sum(intervals)+u[:,-1],0)
    return (np.sum(b_show*(row['alpha']*W+row['theta']/unit*t)+row['beta']*I,axis=1)+row['gamma']*O)*unit


def save_result(model, decision, D_hat, N, unit, case_dir, row,
                preprocessing_seconds, solve_seconds, raw, timed_out=False, safe_bound=None):
    count = int(model.SolCount)
    gap = model_attr(model, 'MIPGap') if count else None
    if count:
        bits = np.array([[decision[k,p].X for p in range(3)] for k in range(N-1)])
        rounded = np.rint(bits)
        intervals = rounded @ np.asarray(D_hat)
        if (not np.allclose(bits, rounded, rtol=0, atol=1e-6)
                or not np.isin(rounded, [0, 1]).all()
                or np.any(intervals < D/unit - 1e-9)
                or np.any(intervals > 7*D/unit + 1e-9)
                or np.any(intervals[0] > intervals + 1e-9)):
            if timed_out:
                row.update(total_seconds=preprocessing_seconds+solve_seconds,
                           mip_gap_percent=None)
                write_row(case_dir, row)
                return
            raise RuntimeError('Invalid binary3 incumbent')
        audit = float(np.mean(recursive_costs(raw, intervals, row, unit)))
        obj = model_attr(model, 'ObjVal')
        if obj is None or abs(audit - obj*unit) > AUDIT_TOL:
            # Do not report a gap against an unverified incumbent objective.
            print('WARNING: incumbent objective failed recursive audit; gap left blank.', flush=True)
            gap = None
        elif timed_out:
            # An interrupted MIPSOL may affect the final solver gap.
            # Use the bound saved before interruption and the audited incumbent.
            gap = None
            if (safe_bound is not None and math.isfinite(float(safe_bound))
                    and abs(safe_bound) < 1e100 and safe_bound <= obj + 1e-8):
                if abs(obj) > 0:
                    gap = max(0.0, (obj - safe_bound) / abs(obj))
                elif abs(safe_bound) <= 1e-8:
                    gap = 0.0
    row.update(total_seconds=preprocessing_seconds+solve_seconds,
               mip_gap_percent=None if gap is None else 100*gap)
    write_row(case_dir, row)


def save_failure(case_dir, row, start, exc):
    row.update(total_seconds=time.perf_counter()-start, mip_gap_percent=None)
    print(f'{type(exc).__name__}: {exc}', flush=True)
    write_row(case_dir, row)


def run_method_batch(method, script_file, selected_cases=None):
    """Run only the specified solver, once per selected case."""
    import os
    import subprocess
    import sys
    p=argparse.ArgumentParser(description=f"Run all selected {method} cases (no other solver).")
    p.add_argument('--cases', nargs='+', choices=CASES,
                   default=selected_cases if selected_cases is not None else [case for case in CASES if case != 'baseline'])
    p.add_argument('--data-dir',type=Path,default=ROOT/'data')
    p.add_argument('--results-dir', type=Path, default=ROOT / 'results')
    p.add_argument('--scenarios',type=int,default=DEFAULT_S)
    p.add_argument('--patients',type=int,default=DEFAULT_N)
    p.add_argument('--alpha',type=float,default=ALPHA)
    p.add_argument('--time-limit',type=float,default=DEFAULT_TIME_LIMIT)
    p.add_argument('--mip-gap',type=float,choices=[0.0],default=DEFAULT_GAP)
    p.add_argument('--threads',type=int,default=0)
    p.add_argument('--solver-seed',type=int,default=0)
    a=p.parse_args()
    if not (math.isfinite(a.alpha) and a.alpha>0 and math.isfinite(a.time_limit) and a.time_limit>=0 and 0<=a.mip_gap<1 and a.patients>=2 and a.scenarios>=1 and a.threads>=0 and a.solver_seed>=0):
        p.error('Invalid experiment options')
    if not a.data_dir.is_dir():
        p.error('Shared data missing. Run generate_data.py in PyCharm first.')
    for case in a.cases:
        folder = a.data_dir/case
        if not all((folder/name).is_file() for name in ('data_config.json','u.npy','ksi.npy','b.npy')):
            p.error(f'Missing data for {case}; use a new empty data directory or complete generate_data.py first')
        meta = json.loads((folder/'data_config.json').read_text(encoding='utf-8'))
        if (meta.get('S'),meta.get('N')) != (a.scenarios,a.patients) or any(meta.get(k)!=v for k,v in CASES[case].items()):
            p.error(f'Data for {case} do not match experiment parameters. Use a fresh data directory; existing data will not be overwritten.')
    results=a.results_dir.resolve()
    results.mkdir(parents=True,exist_ok=True)
    common = ['--data-dir', str(a.data_dir.resolve()), '--results-dir', str(results),
            '--scenarios',str(a.scenarios),'--patients',str(a.patients),'--alpha',str(a.alpha),
            '--time-limit',str(a.time_limit),'--mip-gap',str(a.mip_gap),'--threads',str(a.threads),'--solver-seed',str(a.solver_seed)]
    failures=[]
    jobs=list(dict.fromkeys(a.cases))
    for index,case in enumerate(jobs,1):
        print(f'[{index}/{len(jobs)}] {case} / {method}',flush=True)
        command=[sys.executable,'-u',str(Path(script_file).resolve()),'--case',case,*common]
        # Inherit the console; never redirect to a log file.
        completed = subprocess.run(command, cwd=ROOT)
        if completed.returncode:
            failures.append((case,method,completed.returncode))
            print(f'  FAILED: {case}',flush=True)
    print('Results:',results)
    if failures:
        print('Failed jobs:',failures)
        return 1
    return 0

