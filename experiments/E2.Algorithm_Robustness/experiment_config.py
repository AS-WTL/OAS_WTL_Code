"""Table EC.2: one-factor-at-a-time design, values in minutes."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent
BASE = dict(p_ns=0.1, mu_ksi=21, sigma_ksi=12, u_upper=10, mu_u=-9, sigma_u=15)
LEVELS = {
    'p_ns': (0.1, 0.2, 0.3),
    'mu_ksi': (17, 21, 25),
    'sigma_ksi': (8, 12, 16),
    'u_upper': (10, 15, 30),
    'mu_u': (-9, 0, 5),
    'sigma_u': (10, 15, 20),
}
CASES = {'baseline': BASE.copy()}
TABLE_COLUMNS = []
for parameter, levels in LEVELS.items():
    for value in levels:
        case = 'baseline' if value == BASE[parameter] else f'{parameter}_{value:g}'
        if case != 'baseline':
            CASES[case] = dict(BASE, **{parameter: value})
        TABLE_COLUMNS.append((parameter, value, case))

UNIT = 24
D = 6
T = 240
W = 75
THETA = 75
ALPHA = 0.1
BETA = 1
GAMMA = 1.5
DEFAULT_N = 10
DEFAULT_S = 750
S_MASTER = 200
K = 50
EPSILON = 1e-3
DEFAULT_SEED = 2026
DEFAULT_TIME_LIMIT = 7200  # total algorithm time; 0 disables limit
DEFAULT_GAP = 0.0  # fixed relative optimality gap for Appendix E.1
