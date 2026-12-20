# -*- coding: utf-8 -*-
"""Appendix E.3. M-ILSM for Wbar = 60 minutes."""
from e3_common import boundary_margins, load_data, save_schedule, unit
from e3_m_ilsm import run_instance

W_minutes = 60
THETAS = (15, 45, 75, 90)
TimeLimit = 1e100
MIPGap = 0.00
MIPGapAbs = 1e-10



def main():
    raw = load_data()
    # Reachable states depend on the sample and waiting limit, independently of theta.
    eta = boundary_margins(raw, W_minutes / unit)
    for theta_original in THETAS:
        minutes = run_instance(raw, eta, W_minutes, theta_original, TimeLimit, MIPGap, MIPGapAbs)
        save_schedule(W_minutes, theta_original, minutes)


if __name__ == "__main__":
    main()
