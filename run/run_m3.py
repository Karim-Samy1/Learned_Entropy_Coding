"""Run the final matched-quality JPEG entropy coding comparison."""

import argparse
from pathlib import Path

from m3_utils.evaluation import run_evaluation

ROOT = Path(__file__).resolve().parents[1]


def main():
    print("Running M3...", flush=True)
    input_dir            = ROOT / "data" / "kodak"
    model                = ROOT / "outputs" / "m2_results" / "model.npz"
    output_dir           = ROOT / "outputs" / "m3_results"
    qualities            = [75]
    run_evaluation(input_dir, model, output_dir, qualities)
   

if __name__ == "__main__":
    main()
