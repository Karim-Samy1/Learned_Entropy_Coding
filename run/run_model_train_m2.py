"""Train, encode and decode a separate M2 Kodak example."""

import subprocess
import sys
from pathlib import Path

from m1_utils.context_model import decode, encode
from m2_utils.model_training import training

ROOT = Path(__file__).resolve().parents[1]


def main():

    ##############################################
    ## M1: Run the M1 baseline to create a JPEG and extract its coefficients
    print("Running M1...", flush=True)
    subprocess.run([sys.executable, "-m", "run.run_m1"], cwd=ROOT, check=True)
    ##############################################

    output = ROOT / "outputs" / "m2_results"
    output.mkdir(parents=True, exist_ok=True)
    baseline = ROOT / "outputs" / "m1_results" / "baseline.jpg"
    model = output / "model.npz"
    archive = output / "image.lec"
    decoded = output / "decoded.jpg"

    training(ROOT / "data" / "div2k" / "pilot-train", model, quality=75)
    encode(baseline, model, archive)
    decode(archive, model, decoded)

if __name__ == "__main__":
    main()
