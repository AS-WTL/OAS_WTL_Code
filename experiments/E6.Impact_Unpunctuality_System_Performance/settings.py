"""Appendix E.5 fixed parameters; minutes unless stated otherwise."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
S, N, UNIT, STEP, SESSION = 1000, 10, 24, 6, 240
ALPHA, BETA, GAMMA = 0.1, 1.0, 1.5
W_BAR, THETA = 60, 75
LOWER, UPPER = -20, 20
P_NS, SERVICE_MU, SERVICE_SD, SERVICE_MAX = 0.1, 21, 12, 75
DIGITS = 4
MU_CASES = tuple((mu, 12) for mu in (-10, -5, 0, 5, 10))
SD_CASES = tuple((0, sd) for sd in (4, 8, 12, 16, 20))
CASES = tuple(dict.fromkeys(MU_CASES + SD_CASES))
# Fixed common random seed for all E.5 instances.
BASE_SEED = 3103
TICKS = 10**12
FIELDS = (
    "mu", "sigma", "schedule_minutes", "objective_value",
    "Total_Cost(objective_value_unscaled)", "avg_WaitTime", "avg_IdleTime",
    "avg_Overtime", "avg_Diversion_rate",
)

def u_file(case):
    mu, sd = case
    return f"u_mu{mu}_sigma{sd}.npy"

def sample_spec():
    return {
        "S": S, "N": N, "unit_minutes": UNIT, "significant_digits": DIGITS,
        "alpha": ALPHA, "beta": BETA, "gamma": GAMMA, "Wbar": W_BAR, "theta": THETA,
        "unpunctuality_bounds_minutes": [LOWER, UPPER],
        "service_lognormal_minutes": {"mean": SERVICE_MU, "sd": SERVICE_SD,
                                      "bounds": [0, SERVICE_MAX]},
        "no_show_probability": P_NS, "data_seed": BASE_SEED,
        "cases": [{"mu": m, "sigma": s,
                   "file": u_file((m,s))} for m,s in CASES],
    }
