"""Final JPEG versus learned entropy coding evaluation."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from m1_utils.baseline import images_in, make_jpeg
from m2_utils import bitrate_comparison
from m2_utils.bitrate_comparison import summarize
from m1_utils.context_model import decode, encode
from m3_utils import arithmetic
from m3_utils.arithmetic import CODER



    
# Reuse M2's evaluation loop with the M3 arithmetic coder.
def evaluate(input_dir, model, quality, output):
    return bitrate_comparison.evaluate(Path(input_dir), model, quality, output,
                                       coder=arithmetic)


def verify_reconstruction(baseline, reconstructed):
    if not np.array_equal(baseline, reconstructed):
        raise ValueError("Decoded JPEG pixels do not match the baseline JPEG")

    
# Compare JPEG and custom M3 coding and save a reproducible demo.
def run_evaluation(input_dir, model_path, output_dir, qualities):
    input_dir = Path(input_dir)
    model_path = Path(model_path)
    output_dir = Path(output_dir)
    qualities = list(qualities)

    images = images_in(input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # M3 uses its own arithmetic encoder and decoder for every measurement.
    all_rows = []
    summaries = []
    for quality in qualities:
        rows = evaluate(input_dir, model_path, quality, output_dir / f"quality-{quality}.csv")
        all_rows.extend(rows)
        summaries.append({
            "quality": quality,
            **summarize(rows, model_path.stat().st_size, include_scan_bpp=True),
        })

    table_path = output_dir / "comparison.csv"
    with table_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)

    # Record the model hash so the checkpoint used for this run can be identified.
    summary = {
        "coder": CODER,
        "model": str(model_path.resolve()),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "evaluation_directory": str(input_dir.resolve()),
        "qualities": summaries,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Keep one complete example in addition to the temporary files used for evaluation.
    demo = output_dir / "demo"
    demo.mkdir(exist_ok=True)
    baseline = demo / "baseline.jpg"
    archive = demo / "image.lec"
    decoded = demo / "decoded.jpg"
    make_jpeg(images[0], baseline, qualities[0])
    encode(baseline, model_path, archive, coder=arithmetic)
    decode(archive, model_path, decoded, coder=arithmetic)
    with Image.open(baseline) as reference, Image.open(decoded) as reconstructed:
        verify_reconstruction(np.asarray(reference.convert("RGB")),
                              np.asarray(reconstructed.convert("RGB")))

    print(f"Saved final comparison to {table_path}")
    return summary
