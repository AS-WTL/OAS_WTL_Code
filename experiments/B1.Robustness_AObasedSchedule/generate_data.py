"""Generate scenario arrays for the two full factorial designs."""
import random
import numpy as np
from scipy.stats import truncnorm
from common import CASES, DATA, S, N, UNIT, XI_SD, XI_MAX


SEED = 12531565


def rounded(values):
    return np.array([float(format(x, ".4g")) for x in values.flat]).reshape(values.shape)


def generate():
    # Common random numbers across all 162 parameter settings.
    uniforms = np.random.RandomState(SEED).random_sample((S, 2, N))
    rng = random.Random(SEED)
    attendance = np.fromiter((rng.random() for _ in range(N*S)), float).reshape(N, S).T
    for i, (xi, r, mu, sd, p) in enumerate(CASES, 1):
        sigma = np.sqrt(np.log(1 + (XI_SD/xi)**2))
        loc = np.log(xi/UNIT) - sigma**2 / 2
        upper = (np.log(XI_MAX/UNIT) - loc) / sigma
        service = np.exp(truncnorm.ppf(uniforms[:, 1], -np.inf, upper,
                                       loc=loc, scale=sigma))
        arrivals = truncnorm.ppf(uniforms[:, 0], (-r-mu)/sd, (r-mu)/sd,
                                 loc=mu/UNIT, scale=sd/UNIT)
        b = (attendance >= p).astype(np.int8)
        u = rounded(np.where(b, arrivals, r/UNIT))
        ksi = rounded(np.where(b, service, 0.0))
        folder = DATA / f"data{i}"
        folder.mkdir(parents=True, exist_ok=True)
        for name, values in (("u", u), ("ksi", ksi), ("b", b)):
            np.save(folder / (name + ".npy"), values)
    print(f"Generated {len(CASES)} cases with {S} scenarios each in {DATA}")


if __name__ == "__main__":
    generate()
