"""Shared experimental parameters. Edit only here for all entry scripts."""
import numpy as np
S_set = [500, 750, 1000, 1500]
N_set = [8, 10]
W_set = [60, 75]
theta_set = [60, 75, 90]
S_RETAINED = 200
K = 50
epsilon = 1e-3
unit = 24
D = 6
trans = unit / D
decode = 2 ** np.arange(3)[::-1]
P = int(decode.sum())  # maximum number of 6-minute steps, not bit count
BIT_WEIGHTS = decode / trans
T = 240 / unit
beta, gamma = 1, 1.5
TimeLimit = 7200
SLEEP_SECONDS = 30
WARM_LOCAL_PASSES = 5
USE_WARM_START = True
ROOT_ACCELERATION = True
ROOT_ORDINARY_ROUNDS = 3
ROOT_MAX_ROUNDS = 6
ROOT_LAG_TOP_K = 100
ROOT_LAG_SECONDS = 0.5
ROOT_BUDGET_SECONDS = 180  # soft budget
ROOT_TOL = 1e-5
INTEGER_TOL = 1e-8
AGG_TOL = 1e-5
# The direct SAA benchmark has no decomposition callback. Same warm start.
SAA_WARM_START = True
# Optional per-model thread limit; None leaves Gurobi default unchanged.
THREADS = None
assert tuple(decode) == (4, 2, 1) and P == 7
