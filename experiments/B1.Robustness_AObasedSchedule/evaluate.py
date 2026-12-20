"""Re-evaluate the AO incumbent with unchanged scenarios and appointment times."""
import ast
import csv
import math

import numpy as np
from common import (CASES, N, STEP, BITS, UNIT, T, TICKS, ALPHA, BETA, GAMMA,
                    THETA, W_LIMIT, RESULTS, OBJ, AO_FIELDS, fields, key,
                    load_case, read_cases)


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
    if rule == "FAFS":
        order = np.argsort(arrivals, axis=1, kind="stable")
    for k in range(N):
        if rule == "AO":
            j = k
        elif rule == "FAFS":
            j = order[:, k]
        elif rule == "LAR":
            # Among patients present choose the smallest max(A,R).
            # If none are present, choose the next arrival (not a global LAR sort).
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


def evaluate(directory=RESULTS):
    ao = read_cases("AO.csv", AO_FIELDS, directory)
    computed = {"FAFS": [], "LAR": []}
    for i, case in enumerate(CASES, 1):
        x = ast.literal_eval(ao[i]["schedule_minutes"])
        value = float(ao[i][OBJ])
        samples = load_case(i)
        verify_ao(samples, x, value)
        for rule, rows in computed.items():
            alt = cost(samples, x, rule)
            if alt <= 0 or not math.isfinite(alt):
                raise ValueError(f"data{i}: undefined {rule} gap")
            rows.append(key(case) + [alt, 100 * (value - alt) / alt])
    for rule, rows in computed.items():
        with (directory / f"{rule}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(fields(rule))
            writer.writerows(rows)
    print(f"Evaluated {len(CASES)} schedules under FAFS and LAR.")


if __name__ == "__main__":
    evaluate()
