"""Independent scenario samples using the source model's distributions."""
import random
import numpy as np
from scipy.stats import truncnorm

UNIT = 24
BASE_SEED = 2026

def generate_data(S, N, seed):
    """Return equally weighted scenarios in 24-minute units."""
    rng = np.random.RandomState(seed)
    rng_b = random.Random(int(seed))
    # Retain the original sampling order: N arrivals then N service times
    # for each scenario, followed by Bernoulli draws in patient-major order.
    r = rng.random_sample((S, 2, N))
    u_lb, u_ub, u_mean, u_sigma = -30/UNIT, 10/UNIT, -9/UNIT, 15/UNIT
    a, b = (u_lb-u_mean)/u_sigma, (u_ub-u_mean)/u_sigma
    u = truncnorm.ppf(r[:, 0, :], a, b, loc=u_mean, scale=u_sigma)
    ksi_mean, ksi_sigma, ksi_ub = 21/UNIT, 12/UNIT, 75/UNIT
    sigma_ln = np.sqrt(np.log(1+(ksi_sigma/ksi_mean)**2))
    mu_ln = np.log(ksi_mean)-0.5*sigma_ln**2
    d = (np.log(ksi_ub)-mu_ln)/sigma_ln
    ksi = np.exp(truncnorm.ppf(r[:, 1, :], -np.inf, d,
                              loc=mu_ln, scale=sigma_ln))
    attendance = np.fromiter((rng_b.random() >= 0.1 for _ in range(S*N)),
                             dtype=np.int8, count=S*N).reshape(N, S).T.copy()
    u[attendance == 0] = u_ub
    ksi[attendance == 0] = 0.0
    # Same four significant digits in scaled units as the source.
    def round_sig4(x):
        return np.fromiter((float(format(v, '.4g')) for v in x.ravel()),
                           dtype=float, count=x.size).reshape(x.shape)
    return {'u': round_sig4(u), 'ksi': round_sig4(ksi), 'b': attendance}

def replication_seed(S, m, stream):
    """Independent reproducible random streams for size, replication and purpose."""
    return int(np.random.SeedSequence([BASE_SEED, S, m, stream])
               .generate_state(1, dtype=np.uint32)[0])
