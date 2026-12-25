"""Compare the two optimal schedules under the same real-time LAR policy."""
import ast
import math

import numpy as np
from common import (CASES, N, STEP, BITS, UNIT, T, TICKS, ALPHA, BETA, GAMMA,
                    THETA, W_LIMIT, RESULTS, SCHEDULE_FIELDS, COST_FIELDS,
                    COMPARISON, key, load_case, read_cases, write_csv)


def check_schedule(x):
    if (not isinstance(x, list) or len(x) != N-1 or
            any(type(v) is not int or v % STEP or not STEP <= v <= STEP*sum(BITS)
                for v in x) or x[0] != min(x)):
        raise ValueError(f"Invalid appointment intervals {x}")


def cost(samples, x, rule):
    check_schedule(x)
    u, ksi, show = samples
    size = len(u)
    # Integer time comparisons avoid floating-point errors at ties and at W_LIMIT.
    times = np.cumsum([0] + x, dtype=np.int64) * TICKS // UNIT
    arrivals = times + np.rint(u * TICKS).astype(np.int64)
    service = np.rint(ksi * TICKS).astype(np.int64)
    lar = np.maximum(times, arrivals)
    limit = W_LIMIT * TICKS // UNIT
    now = np.zeros(size, dtype=np.int64)
    pending = np.ones_like(show, dtype=bool)
    rows = np.arange(size)
    inf = np.iinfo(np.int64).max
    total = np.zeros(size)
    for k in range(N):
        if rule == "AO":
            j = k
        elif rule == "LAR":
            # Among patients present choose the smallest max(A,R).
            # If no one is present, advance to the next arrival. For equal
            # arrivals, the earlier appointment has weakly smaller priority.
            # np.argmin resolves any remaining tie by appointment index.
            ready = pending & (arrivals <= now[:, None])
            first_ready = np.argmin(np.where(ready, lar, inf), axis=1)
            first_arrival = np.argmin(np.where(pending, arrivals, inf), axis=1)
            j = np.where(ready.any(axis=1), first_ready, first_arrival)
            pending[rows, j] = False
        else:
            raise ValueError(rule)
        start = np.maximum(now, arrivals[rows, j])
        delay = np.maximum(start - lar[rows, j], 0)
        diverted = delay >= limit
        wait = np.minimum(delay, limit)
        total += BETA * (start-now) * UNIT / TICKS
        total += show[rows, j] * (ALPHA * wait * UNIT / TICKS + THETA * diverted)
        now = start + np.where(diverted, 0, service[rows, j])
    total += GAMMA * np.maximum(now - T*TICKS//UNIT, 0) * UNIT / TICKS
    return float(total.mean())


def verify_ao(samples, x, value):
    actual = cost(samples, x, "AO")
    if not math.isclose(actual, value, rel_tol=1e-7, abs_tol=1e-6):
        raise ValueError(f"AO cost mismatch: simulation {actual}, incumbent {value}")


def gap_percent(ao_lar, lar_star):
    """Cost saving from reoptimizing in LAR, relative to keeping the AO schedule."""
    if not (math.isfinite(ao_lar) and math.isfinite(lar_star) and ao_lar > 0 and lar_star >= 0):
        raise ValueError("Invalid costs for the LAR comparison")
    if lar_star > ao_lar:
        raise ValueError("LAR optimum exceeds the cost of a feasible AO schedule under LAR")
    return 100.0 * (ao_lar - lar_star) / ao_lar


def evaluate(directory=RESULTS, output=None):
    ao = read_cases("AO.csv", SCHEDULE_FIELDS, directory)
    lar = read_cases("LAR.csv", SCHEDULE_FIELDS, directory)
    rows = []
    for i, case in enumerate(CASES, 1):
        samples = load_case(i)
        x_ao = ast.literal_eval(ao[i]["schedule_minutes"])
        x_lar = ast.literal_eval(lar[i]["schedule_minutes"])
        # Both costs in the ratio use LAR on exactly the same 750 scenarios.
        baseline = cost(samples, x_ao, "LAR")
        optimum = cost(samples, x_lar, "LAR")
        try:
            gap = gap_percent(baseline, optimum)
        except ValueError as exc:
            raise ValueError(f"data{i}: {exc}") from exc
        rows.append(key(case) + [baseline, optimum, gap])
    write_csv(directory if output is None else output, COMPARISON, COST_FIELDS, rows)
    print(f"Compared {len(rows)} cases under LAR.")


if __name__ == "__main__":
    evaluate()
