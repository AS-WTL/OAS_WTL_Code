# -*- coding: utf-8 -*-
"""Appendix E.5: sensitivity to the SD of unpunctuality; mu_u=0."""
from experiment import run
from settings import SD_CASES
if __name__ == "__main__":
    run(SD_CASES, "sigma", "u_sigma.csv")
