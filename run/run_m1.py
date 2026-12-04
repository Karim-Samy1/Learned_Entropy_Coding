"""Create a Kodak JPEG baseline and extract its quantized coefficients."""

import subprocess
import sys
from pathlib import Path

import numpy as np

from m1_utils.baseline import make_jpeg, extract_coefficients
from common.npz_reader import read_npz

ROOT = Path(__file__).resolve().parents[1]


def main():
    output = ROOT / "outputs" / "m1_results"
    output.mkdir(parents=True, exist_ok=True)
    baseline_path = output / "baseline.jpg"
    coefficients_path = output / "coefficients.npz"

    ref_image = ROOT / "data" / "kodak" / "kodim01.png"
    quality = 75

    # Convert the image to JPEG format (classical JPEG/JPEG2000 transform DCT)
    make_jpeg(ref_image, baseline_path, quality)

    # Extract the coefficients from the JPEG file
    extract_coefficients(baseline_path, coefficients_path)

    # Print the coefficients
    with np.load(coefficients_path, allow_pickle=False) as archive:
        print({key: (archive[key].shape, str(archive[key].dtype)) for key in archive.files})

    # Convert the coefficients.npz to CSV format
    read_npz(output, "coefficients")


if __name__ == "__main__":
    main()
