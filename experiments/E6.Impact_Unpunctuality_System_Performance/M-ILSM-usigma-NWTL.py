# -*- coding: utf-8 -*-
"""Ignoring waiting time limits: sensitivity to the standard deviation of unpunctuality."""

import time

import model
from experiment import save_rows
from m_ilsm_core import run_instance
from settings import (
    SD_CASES, DATA, RESULTS, N, UNIT, SERVICE_MAX, LOWER, UPPER,
)

# A nonbinding waiting-time limit: every feasible virtual waiting time is
# bounded above by (N-1)*SERVICE_MAX + N*max(abs(LOWER), abs(UPPER)).
# Use the next strictly larger multiple of UNIT (888 minutes).
# Therefore no patient can reach this limit, and the model is NWTL.
WAIT_UPPER_BOUND = (N - 1) * SERVICE_MAX + N * max(abs(LOWER), abs(UPPER))
NWTL_W_BAR = (WAIT_UPPER_BOUND // UNIT + 1) * UNIT


def solve_nwtl(raw):
    # The existing M-ILSM routine also calls model.evaluate to check its
    # objective. Use NWTL parameters for that evaluation during this solve.
    # Restore the actual WTL parameters even if the solver raises an error.
    original_wbar, original_theta = model.W_BAR, model.THETA
    try:
        model.W_BAR = NWTL_W_BAR
        model.THETA = 0
        return run_instance(raw, NWTL_W_BAR, 0)
    finally:
        model.W_BAR = original_wbar
        model.THETA = original_theta


if __name__ == "__main__":
    # Use the same scenarios as the WTL sensitivity experiment.
    if not (DATA / "data_config.json").is_file():
        raise FileNotFoundError("Existing WTL scenario data are required in data/.")
    samples = model.load_samples()
    path = RESULTS / "u_sigma_NWTL.csv"
    rows = []

    for i, case in enumerate(SD_CASES, 1):
        start = time.perf_counter()
        print(f"[{i}/{len(SD_CASES)}] mu={case[0]}, sigma={case[1]}", flush=True)

        # Stage 1: optimize the schedule in the NWTL system.
        schedule, nwtl_objective = solve_nwtl(samples[case])

        # Stage 2: evaluate that fixed schedule in the actual WTL system.
        # W_BAR=60 and THETA=75 have been restored by solve_nwtl().
        row = model.make_row(case, samples[case], schedule)
        rows.append(row)
        save_rows(path, rows, "sigma")

        print(f"  NWTL schedule={schedule}, "
              f"NWTL objective={nwtl_objective:.10f}, "
              f"WTL total cost={row['Total_Cost(objective_value_unscaled)']:.10f}, "
              f"seconds={time.perf_counter()-start:.3f}; saved {path}", flush=True)
