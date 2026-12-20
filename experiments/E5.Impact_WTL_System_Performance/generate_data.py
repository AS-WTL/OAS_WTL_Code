"""Generate the shared scenario data using the original notebook distributions."""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import scipy
from scipy.stats import truncnorm

parser = argparse.ArgumentParser()
parser.add_argument('--scenarios', type=int, default=1000)
parser.add_argument('--patients', type=int, default=10)
parser.add_argument('--seed', type=int, default=2380)
parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent / 'data')
args = parser.parse_args()
if args.scenarios < 1 or args.patients < 2:
    parser.error('Require scenarios >= 1 and patients >= 2')

S = args.scenarios
N = args.patients
np.random.seed(args.seed)
random.seed(args.seed)

# Init
u = np.zeros((S, N))
ksi = np.zeros((S, N))
b = np.ones((S, N), dtype=np.int8)  # 1: shows up; 0: no-show

no_show_prob = 0.1

# Distribution
unit = 24
u_ub = 10 / unit
u_lb = -30 / unit  #
u_mean = -9 / unit
u_sigma = 15 / unit  #

ksi_ub = 75 / unit  #
ksi_lb = 0  # 5minutes
ksi_mean = 21 / unit  #
ksi_sigma = 12 / unit  #


def sampling():
    # Truncated Normal Distribution
    a, b = (u_lb - u_mean) / u_sigma, (u_ub - u_mean) / u_sigma
    u_samples = truncnorm.rvs(a, b, loc=u_mean, scale=u_sigma, size=N)

    # Truncated LogNormal Distribution
    # 已知：对数正态本身的 均值=ksi_mean，标准差=ksi_sigma
    mu_X = ksi_mean
    sigma_X = ksi_sigma

    # 转换为 对数域 ln(ksi) 的正态分布参数（核心正确步骤）
    sigma_ln = np.sqrt(np.log(1 + (sigma_X ** 2) / (mu_X ** 2)))
    mu_ln = np.log(mu_X) - 0.5 * (sigma_ln ** 2)

    # 截断上下限（转换到对数空间）
    c = -np.inf if ksi_lb == 0 else (np.log(ksi_lb) - mu_ln) / sigma_ln
    d = (np.log(ksi_ub) - mu_ln) / sigma_ln

    # 采样
    z_samples = truncnorm.rvs(c, d, loc=mu_ln, scale=sigma_ln, size=N)
    ksi_samples = np.exp(z_samples)
    return u_samples, ksi_samples


for s in range(S):
    u[s], ksi[s] = sampling()

for k in range(N):
    for s in range(S):
        rand = random.random()
        if rand < no_show_prob:
            b[s, k] = 0
            u[s][k] = u_ub
            ksi[s][k] = 0


# Round the stored samples to FOUR SIGNIFICANT DIGITS, not four decimal places.
# Round only once, before saving; no time-unit conversion is needed in the solvers.
def round_sig4(arr):
    return np.array([float(format(v, '.4g')) for v in arr.ravel()]).reshape(arr.shape)


u = round_sig4(u)
ksi = round_sig4(ksi)

# Save all generated samples as NumPy arrays (24-minute time units).
output = args.output_dir
output.mkdir(parents=True, exist_ok=True)
arrays = {'u': u, 'ksi': ksi, 'b': b}
config = {'seed': args.seed, 'S': S, 'N': N, 'raw_unit_minutes': unit, 'significant_digits': 4,
     'rounding_basis': 'stored 24-minute units', 'b_definition': '1=show-up; 0=no-show',
     'no_show_probability': no_show_prob, 'unpunctuality_minutes': {'mean': -9, 'sd': 15, 'lower': -30, 'upper': 10},
     'service_minutes': {'mean_before_truncation': 21, 'sd_before_truncation': 12, 'lower': 0, 'upper': 75},
     'numpy_version': np.__version__, 'scipy_version': scipy.__version__}
config_path = output / 'data_config.json'
if any(output.iterdir()):
    # Re-running the generator on the supplied data is safe and reproducible.
    existing = json.loads(config_path.read_text(encoding='utf-8')) if config_path.is_file() else {}
    same_config = all(existing.get(k) == v for k, v in config.items()
                      if k not in ('numpy_version', 'scipy_version'))
    if not same_config or not all(
        (output / f'{key}.npy').is_file() and
        np.array_equal(np.load(output / f'{key}.npy', allow_pickle=False), values)
        for key, values in arrays.items()
    ):
        parser.error('Different data found. Use an empty --output-dir to preserve the existing files.')
    print(f'Existing sample matches seed={args.seed}, S={S}, N={N}. Files unchanged.')
else:
    for key, values in arrays.items():
        np.save(output / f'{key}.npy', values)
    config_path.write_text(json.dumps(config, indent=2), encoding='utf-8')
    print(f'Saved seed={args.seed}, S={S}, N={N} to {output}')
