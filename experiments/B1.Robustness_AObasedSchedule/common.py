"""Shared Appendix B parameters, paths, and CSV schema."""
import csv
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
S, N = 500, 10
UNIT, STEP, T, W_LIMIT = 24, 6, 240, 60
ALPHA, BETA, GAMMA, THETA = 0.1, 1.0, 1.5, 75
XI_SD, XI_MAX = 12, 75
BITS = (4, 2, 1)
GAP = 0.0
TICKS = 10**11  # ticks per stored time unit
LEVELS = ((24, 30), (10, 15, 20), (-5, 0, 5), (5, 10, 15), (0.05, 0.15, 0.25))
CASES = list(product(*LEVELS))  # xi_mean, half-range, u_mean, u_sigma, p_ns
KEY = ["xi_mean", "u_range", "u_mean", "u_sigma", "p_ns"]
OBJ = "unscaled objective value"
AO_FIELDS = KEY + ["schedule_minutes", OBJ]


def fields(rule):
    return KEY + [rule + " Cost", rule + " Gap"]


def key(case):
    xi, r, mu, sd, p = case
    return [xi, f"({-r},{r})", mu, sd, p]


def load_case(i):
    folder = DATA / f"data{i}"
    u, q, b = (np.load(folder / (name + ".npy"), allow_pickle=False)
               for name in ("u", "ksi", "b"))
    if any(arr.shape != (S, N) or not np.isfinite(arr).all() for arr in (u, q, b)):
        raise ValueError(f"{folder}: invalid array shape or nonfinite value")
    if not np.isin(b, [0, 1]).all() or np.any(q < 0) or np.any((q == 0) != (b == 0)):
        raise ValueError(f"{folder}: inconsistent attendance and service")
    return u, q, b


def read_cases(filename, columns, directory=RESULTS):
    """Use the five parameter fields as keys, independent of file order."""
    expected = {tuple(map(str, key(c))): i for i, c in enumerate(CASES, 1)}
    rows = {}
    with (directory / filename).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != columns:
            raise ValueError(f"{filename}: expected {columns}")
        for row in reader:
            i = expected.get(tuple(row[k] for k in KEY))
            if i is None or i in rows or None in row or None in row.values():
                raise ValueError(f"{filename}: unknown, duplicate or malformed row {reader.line_num}")
            rows[i] = row
    if len(rows) != len(CASES):
        raise ValueError(f"{filename}: got {len(rows)} cases, expected {len(CASES)}")
    return rows
