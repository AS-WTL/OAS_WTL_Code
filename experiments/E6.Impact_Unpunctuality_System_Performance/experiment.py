"""Shared M-ILSM runner for the two sensitivity experiments."""
import argparse
import csv
import math
import os
import tempfile
import time
from pathlib import Path

from model import load_samples, make_row
from settings import BASE_SEED, FIELDS, RESULTS, THETA, W_BAR

COST_FIELD = "Total_Cost(objective_value_unscaled)"


def save_rows(path, rows, param):
    """Atomically write the requested 8 columns; no duplicate result lines."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (param, *FIELDS[2:])
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="",
                                         dir=path.parent, suffix=".tmp", delete=False) as f:
            tmp = Path(f.name)
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()


def run(cases, param, filename):
    parser = argparse.ArgumentParser(description="Appendix E.5 M-ILSM sensitivity experiment")
    parser.add_argument("--output-dir", type=Path, default=RESULTS,
                        help="default: results/ beside the scripts")
    args = parser.parse_args()
    try:
        from m_ilsm_core import run_instance
    except ImportError as exc:
        raise RuntimeError("M-ILSM requires gurobipy and a Gurobi license.") from exc

    samples = load_samples()
    rows = []
    path = args.output_dir / filename
    print(f"Method=M-ILSM; shared seed={BASE_SEED}; Wbar={W_BAR}, theta={THETA}", flush=True)
    for i, case in enumerate(cases, 1):
        start = time.perf_counter()
        print(f"[{i}/{len(cases)}] mu={case[0]}, sigma={case[1]}", flush=True)
        raw = samples[case]
        x, obj = run_instance(raw, W_BAR, THETA)
        row = make_row(case, raw, x)
        if not math.isclose(obj, row["objective_value"], abs_tol=1e-8, rel_tol=1e-7):
            raise RuntimeError("Solver objective disagrees with audited cost; result not written.")
        rows.append(row)
        save_rows(path, rows, param)
        print(f"  schedule={x}, total cost={row[COST_FIELD]:.10f}, "
              f"seconds={time.perf_counter()-start:.3f}; saved {path}", flush=True)
