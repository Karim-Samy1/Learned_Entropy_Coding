## M2: measure preliminary rates after verifying equal JPEG reconstruction.

import csv
import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np     # Compare reconstructed pixels and calculate RGB MSE.
from PIL import Image  # Decode images into RGB arrays for evaluation.

from m2_utils.jpeg_scan import entropy_scan_bytes
from m1_utils.context_model import decode, encode
from m2_utils.model_training import images_in, make_jpeg

# Return RGB PSNR in dB for 8-bit arrays, or infinity for zero MSE.
def psnr(reference, reconstructed):
    ####################################################################
    # MSE = sum((original - JPEG)**2)/(height*width*3). Float conversion
    # Standard PSNR = 10*log10(255**2/MSE);
    ####################################################################
    difference = reference.astype(np.float64) - reconstructed.astype(np.float64)
    mse = np.mean(difference ** 2)  # Mean squared error over pixels and RGB channels.
    # Identical arrays have zero error, so their PSNR is positive infinity.
    return float("inf") if mse == 0 else 10 * math.log10(255 ** 2 / mse)

# Measure each image, write CSV rows, and return them for aggregation.
def evaluate(input, model, quality, output, *, coder=None):
    """Measure the shared pipeline, optionally using a different entropy coder."""
    codec_options = {} if coder is None else {"coder": coder}
    rows = []
    paths = images_in(input)
    # Temporary JPEG and LEC files are removed after the measurements finish.
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for image in paths:
            # Reuse scratch files; only the CSV survives this evaluation workflow.
            jpeg, archive, decoded = root / "reference.jpg", root / "image.lec", root / "decoded.jpg"
            make_jpeg(image, jpeg, quality)
            # Timings exclude creation of the reference JPEG but include model loading and file I/O.
            start = time.perf_counter()
            
            # encode returns the coded payload length, not the full LEC file size.
            payload_bytes = encode(jpeg, model, archive, **codec_options)
            encode_seconds = time.perf_counter() - start
            start = time.perf_counter()
            
            # Decode checks the model and recovered coefficient hashes.
            decode(archive, model, decoded, **codec_options)
            decode_seconds = time.perf_counter() - start
            
            with Image.open(image) as original, Image.open(jpeg) as baseline, Image.open(decoded) as reconstructed:
                original_pixels = np.asarray(original.convert("RGB"))
                baseline_pixels = np.asarray(baseline.convert("RGB"))
            
            height, width = original_pixels.shape[:2]  # Image height and width in spatial pixels.
            pixels = height * width                    # Count positions, not the three RGB samples per position.
            jpeg_bytes = jpeg.stat().st_size           # Complete baseline JPEG, including headers.
            
            # counts scan bytes including stuffing/restart markers, excluding JPEG headers.
            scan_bytes = entropy_scan_bytes(jpeg.read_bytes())
            lec_bytes = archive.stat().st_size         # Complete LEC header and payload;
            ####################################################################
            # bpp=8*bytes/pixels; 8 converts bytes to bits.
            # For RGB, bpsp=bpp/3; 
            # Reduction=100*(1-learned/baseline); negative means the learned size grew.
            ####################################################################
            rows.append({
                "image": str(image.relative_to(input)),                            # Path relative to the evaluated folder.
                "quality": quality,                                                # JPEG encoder setting; not a percentage or PSNR.
                "width": width,                                                    # Spatial width in pixels.
                "height": height,                                                  # Spatial height in pixels.
                "psnr_db": psnr(original_pixels, baseline_pixels),                 # Original-versus-JPEG quality.
                "jpeg_file_bytes": jpeg_bytes,                                     # Full JPEG size, in bytes.
                "jpeg_scan_bytes": scan_bytes,                                     # Baseline entropy-stage size, in bytes.
                "learned_payload_bytes": payload_bytes,                            # Entropy stream including coder padding.
                "learned_container_bytes": lec_bytes,                              # LEC header plus payload, without model.
                "shared_model_bytes": Path(model).stat().st_size,                  # Same checkpoint for every row.
                "jpeg_bpp": 8 * jpeg_bytes / pixels,                               # Full JPEG bits per spatial pixel.
                "learned_bpp": 8 * lec_bytes / pixels,                             # Full LEC bpp, excluding the model.
                "scan_reduction_percent": 100 * (1 - payload_bytes / scan_bytes),  # Scan versus payload.
                "file_reduction_percent": 100 * (1 - lec_bytes / jpeg_bytes),      # Full file, no model.
                "encode_seconds": encode_seconds,                                  # Encoding elapsed seconds.
                "decode_seconds": decode_seconds,                                  # Decoding elapsed seconds.
                "jpeg_scan_bpp": 8 * scan_bytes / pixels,                          # Baseline entropy-stage bpp, no headers.
            })
            print(f"{image.name}: JPEG scan={scan_bytes} bytes, learned={payload_bytes} bytes")
    # Save the actual measurements; rows keep the same values for summarize().
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} matched-quality comparisons to {destination}")
    return rows

#  Aggregate per-image rows using summed bytes and one shared checkpoint.
def summarize(rows, model_bytes, *, include_scan_bpp=False):
    # Convert CSV strings to integers and sum byte counts before taking ratios.
    totals = {key: sum(int(row[key]) for row in rows) for key in (
        "jpeg_scan_bytes", "learned_payload_bytes", "jpeg_file_bytes", "learned_container_bytes")}
    # Different image sizes require a total spatial-pixel denominator, not mean image bpp.
    pixels = sum(int(row["width"]) * int(row["height"]) for row in rows)
    summary = {
        **totals,                           # Four dataset-wide byte totals from the per-image rows.
        "images": len(rows),                # Number of measured images.
        "pixels": pixels,                   # Sum of image width * height.
        "shared_model_bytes": model_bytes,  # One checkpoint shared by the dataset.
        "scan_reduction_percent": 100 * (1 - totals["learned_payload_bytes"] / totals["jpeg_scan_bytes"]),    # Scan vs. payload.
        "file_reduction_percent": 100 * (1 - totals["learned_container_bytes"] / totals["jpeg_file_bytes"]),  # No model.
        "model_inclusive_reduction_percent": 100 * (1 - (totals["learned_container_bytes"] + model_bytes) / totals["jpeg_file_bytes"]),
        "jpeg_bpp": 8 * totals["jpeg_file_bytes"] / pixels,                   # Full JPEG bits per spatial pixel.
        "learned_bpp": 8 * totals["learned_container_bytes"] / pixels,        # Full LEC bpp, no model.
        "encode_seconds": sum(float(row["encode_seconds"]) for row in rows),  # Total encoding time.
        "decode_seconds": sum(float(row["decode_seconds"]) for row in rows),  # Total decoding time.
    }
    if include_scan_bpp:
        # Sum bytes and spatial pixels first; 
        summary["jpeg_scan_bpp"] = 8 * totals["jpeg_scan_bytes"] / pixels
    return summary

# Run M2 measurements, print scan bpp.
def compare_bit_rate(input, model, quality, output, summary=None):
    rows = evaluate(input, model, quality, output)  # Calculate per-image metrics and write the CSV.
    # Aggregate with the actual checkpoint size and include the scan-only bpp.
    summary_data = summarize(rows, Path(model).stat().st_size, include_scan_bpp=True)
    print(f"Baseline JPEG entropy-scan rate: {summary_data['jpeg_scan_bpp']:.6f} bits/pixel")
    if summary:  # Summary JSON is optional; the CSV and terminal rate are always produced.
        destination = Path(summary)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(summary_data, indent=2), encoding="utf-8")
        print(f"Saved preliminary summary to {destination}")

