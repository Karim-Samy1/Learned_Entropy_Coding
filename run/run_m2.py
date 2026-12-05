"""Run M2 training, coding and preliminary measurements using an M1 JPEG."""

import argparse
import subprocess
import sys
from pathlib import Path

from m1_utils.context_model import decode, encode
from m2_utils.model_training import training
from m2_utils.bitrate_comparison import compare_bit_rate



ROOT = Path(__file__).resolve().parents[1]


def main():
##############################################
## M1    
    print("Running M1...", flush=True)
    subprocess.run([sys.executable, "-m", "run.run_m1"], cwd=ROOT, check=True)

##############################################
## M2
    baseline            = ROOT   / "outputs" / "m1_results" / "baseline.jpg"
    training_dir        = ROOT   / "data"    / "div2k"      / "pilot-train"
    evaluation          = ROOT   / "data"    / "kodak"
    output              = ROOT   / "outputs" / "m2_results"
    model               = output / "model.npz"
    archive             = output / "image.lec"
    decoded             = output / "decoded.jpg"
    comparison_csv      = output / "comparison.csv"
    comparison_summary  = output / "comparison-summary.json"

    quality    = 75

    ## Traning the model, encoding and decoding the baseline JPEG
    training(training_dir, model, quality=quality)
    encode(baseline, model, archive)
    decode(archive, model, decoded)

    # -Measure the bitrate reduction for baseline and learned context model
    compare_bit_rate(evaluation, model,quality, comparison_csv, comparison_summary)




if __name__ == "__main__":
    main()