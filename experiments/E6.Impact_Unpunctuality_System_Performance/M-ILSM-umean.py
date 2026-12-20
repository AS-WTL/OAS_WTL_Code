# -*- coding: utf-8 -*-
"""Appendix E.5: sensitivity to the mean of unpunctuality; sigma_u=12."""
from experiment import run
from settings import MU_CASES
if __name__ == "__main__":
    run(MU_CASES, "mu", "u_mean.csv")
