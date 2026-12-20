"""Generate one common scenario sample using the Appendix E.3 sampling order."""
import argparse
import random
from pathlib import Path
import numpy as np
from scipy.stats import truncnorm

DEFAULT_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_SEED = 2031


def generate_data(output_dir=DEFAULT_DIR, scenarios=1000, patients=10, seed=DEFAULT_SEED):
    """Generate a shared scenario sample without overwriting existing data."""
    output_dir = Path(output_dir)
    if scenarios < 1 or patients < 2:
        raise ValueError("Require scenarios >= 1 and patients >= 2.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Data directory is not empty: {output_dir}")

    S, N = scenarios, patients
    sample_rng = np.random.RandomState(seed)
    no_show_rng = random.Random(seed)
    u = np.zeros((S, N))
    ksi = np.zeros((S, N))
    b = np.ones((S, N), dtype=np.int8)  # 1: shows up; 0: no-show

    no_show_prob = 0.1
    unit = 24
    u_ub = 10 / unit
    u_lb = -30 / unit
    u_mean = -9 / unit
    u_sigma = 15 / unit
    ksi_ub = 75 / unit
    ksi_lb = 0
    ksi_mean = 21 / unit
    ksi_sigma = 12 / unit


    def sampling():
        # Truncated normal distribution for unpunctuality.
        a, b = (u_lb - u_mean) / u_sigma, (u_ub - u_mean) / u_sigma
        u_samples = truncnorm.rvs(a, b, loc=u_mean, scale=u_sigma, size=N, random_state=sample_rng)

        # Truncated lognormal distribution for service duration.
        mu_X = ksi_mean
        sigma_X = ksi_sigma
        sigma_ln = np.sqrt(np.log(1 + (sigma_X ** 2) / (mu_X ** 2)))
        mu_ln = np.log(mu_X) - 0.5 * (sigma_ln ** 2)
        c = -np.inf if ksi_lb == 0 else (np.log(ksi_lb) - mu_ln) / sigma_ln
        d = (np.log(ksi_ub) - mu_ln) / sigma_ln
        z_samples = truncnorm.rvs(c, d, loc=mu_ln, scale=sigma_ln, size=N, random_state=sample_rng)
        ksi_samples = np.exp(z_samples)
        return u_samples, ksi_samples


    # Draw arrival and service samples by scenario, then draw attendance by patient.
    for s in range(S):
        u[s], ksi[s] = sampling()

    for k in range(N):
        for s in range(S):
            rand = no_show_rng.random()
            if rand < no_show_prob:
                b[s, k] = 0
                u[s][k] = u_ub
                ksi[s][k] = 0


    def round_sig4(arr):
        return np.array([float(format(v, '.4g')) for v in arr.ravel()]).reshape(arr.shape)


    u = round_sig4(u)
    ksi = round_sig4(ksi)

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, arr in [('u', u), ('ksi', ksi), ('b', b)]:
        np.save(output_dir / f'{name}.npy', arr)
    print(f'Saved {S} scenarios with {N} patients to {output_dir}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", type=int, default=1000)
    parser.add_argument("--patients", type=int, default=10)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    generate_data(args.output_dir, args.scenarios, args.patients, args.seed)
