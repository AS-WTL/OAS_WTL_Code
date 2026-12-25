"""B2 configuration, read-only access to B1 and the shared CSV schema."""
import csv
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parent
#DATA = ROOT.parent / "B1.Robustness_AObasedSchedule" / "data"
DATA = ROOT.parent / "data"
RESULTS = ROOT / "results"
S, N, B1_N = 750, 7, 10
UNIT, STEP, T, W_LIMIT = 24, 6, 240, 60
ALPHA, BETA, GAMMA, THETA = 0.1, 1.0, 1.5, 75
BITS = (4, 2, 1)
GAP = 0.0  # Gurobi MIP tolerance, independent of the policy comparison
TICKS = 10**11

# The five B1 experiment factors determine the 162 input folders in B1 order.
LEVELS = ((24, 30), (10, 15, 20), (-5, 0, 5), (5, 10, 15), (0.05, 0.15, 0.25))
CASES = list(product(*LEVELS))
KEY = ["xi_mean", "u_range", "u_mean", "u_sigma", "p_ns"]
OBJ = "unscaled objective value"
SCHEDULE_FIELDS = KEY + ["schedule_minutes", OBJ]
COST_AO = "C_LAR_AOdecision"
COST_OPT = "C_LAR_star"
COST_FIELDS = KEY + [COST_AO, COST_OPT, "Gap"]
COMPARISON = "CostComparison.csv"


def key(case):
    xi, r, mu, sd, p = case
    return [xi, f"({-r},{r})", mu, sd, p]


def load_case(i):
    """Select the first N patients of each original B1 scenario without resampling."""
    folder = DATA / f"data{i}"
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing B1 directory: {folder}. Place B1 and B2 side by side.")
    arrays = []
    for name in ("u", "ksi", "b"):
        path = folder / (name + ".npy")
        arr = np.load(path, allow_pickle=False)
        if arr.shape != (S, B1_N) or not np.isfinite(arr).all():
            raise ValueError(f"{path}: expected finite shape {(S, B1_N)}, got {arr.shape}")
        arrays.append(arr[:, :N].copy())
    u, q, b = arrays
    if not np.isin(b, [0, 1]).all() or np.any(q < 0) or np.any((q == 0) != (b == 0)):
        raise ValueError(f"{folder}: inconsistent attendance and service")
    return u, q, b


def read_cases(filename, columns, directory=RESULTS):
    """Match by the five factor levels, independently of file order."""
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


def write_csv(directory, filename, columns, records):
    """Keep a previous complete file intact if an individual solve fails."""
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as tmp:
        path = Path(tmp) / filename
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            for row in records:
                writer.writerow(row)
                f.flush()
        read_cases(filename, columns, Path(tmp))
        path.replace(directory / filename)

