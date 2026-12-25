"""Reproduce B2 from the unmodified B1 data. Run from any working directory."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True

from common import ROOT, DATA, RESULTS, COMPARISON, N
from evaluate import evaluate
#from summary import summarize
from summary import summarize, summarize_optimal_costs

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lar-workers", type=int, default=1,
                        help="independent LAR solves in parallel (default 1)")
    parser.add_argument("--report-only", action="store_true",
                        help="re-evaluate existing schedules and rebuild the report without Gurobi")
    args = parser.parse_args()
    if args.lar_workers < 1:
        parser.error("--lar-workers must be positive")

    print(f"Reading the first {N} columns of the B1 scenarios from {DATA}", flush=True)
    # Stage a whole run before replacing any previous output.
    with TemporaryDirectory(dir=ROOT) as tmp:
        staging = Path(tmp)
        outputs = []
        if args.report_only:
            evaluate(RESULTS, output=staging)
        else:
            import M_ILSM
            import ILSM
            M_ILSM.run(staging)
            ILSM.run(staging, workers=args.lar_workers)

            evaluate(staging)
            outputs.extend(["AO.csv", "LAR.csv"])
        # summarize(staging)
        # RESULTS.mkdir(exist_ok=True)
        # outputs.extend([COMPARISON, "summary.xlsx"])
        # for name in outputs:
        #     (staging / name).replace(RESULTS / name)

        summarize(staging)

        if args.report_only:
            summarize_optimal_costs(RESULTS)
        else:
            summarize_optimal_costs(staging)
            outputs.extend([
                "optimal_cost_gap_cases.csv",
                "optimal_cost_gap_summary.csv"
            ])

        RESULTS.mkdir(exist_ok=True)
        outputs.extend([COMPARISON, "summary.xlsx"])
        for name in outputs:
            (staging / name).replace(RESULTS / name)
    print(f"Saved results to {RESULTS}")


if __name__ == "__main__":
    main()
