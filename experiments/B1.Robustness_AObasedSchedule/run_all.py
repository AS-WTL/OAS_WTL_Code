"""Run Appendix B from sampling through the Excel summary."""
import sys
sys.dont_write_bytecode = True

from generate_data import generate
from SAA import run
from evaluate import evaluate
from summary import summarize


if __name__ == "__main__":
    #generate()
    run()
    evaluate()
    summarize()
