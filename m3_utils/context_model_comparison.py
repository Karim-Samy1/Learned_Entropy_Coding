"""Compare the M2 context model vs context-free model."""

import json
import tempfile
from pathlib import Path

import numpy as np

from m1_utils.baseline import images_in, make_jpeg, read_coefficients
from m1_utils.context_model import ESCAPE, LIMIT
from m2_utils.bitrate_comparison import summarize
from m3_utils.arithmetic import CODER
from m3_utils.evaluation import evaluate

ROOT = Path(__file__).resolve().parents[1]

# Count the same symbols as M2 and save context-on and context-off models
def train_comparison_models(training_dir, output_dir, quality=75):
    images = images_in(training_dir)
    counts = np.zeros((3, 64, 2, 256), dtype=np.float64)
    with tempfile.TemporaryDirectory() as directory:
        jpeg = Path(directory) / "training.jpg"
        for image in images:
            make_jpeg(image, jpeg, quality)
            _, arrays = read_coefficients(jpeg)
            for component, array in enumerate(arrays):
                blocks = array.reshape(-1, 64).astype(np.int32)
                for frequency in range(64):
                    values = blocks[:, frequency]
                    contexts = np.r_[0, (values[:-1] != 0).astype(np.int32)]
                    symbols = np.where(np.abs(values) <= LIMIT, values + LIMIT, ESCAPE)
                    np.add.at(counts[component, frequency], (contexts, symbols), 1)

    # M2 uses Laplace smoothing separately for each context.
    context_counts = counts + 1
    context = (context_counts / context_counts.sum(axis=-1, keepdims=True)).astype(np.float32)
    # Pool raw counts before smoothing, then use the same distribution in both states.
    pooled_counts = counts.sum(axis=2, keepdims=True) + 1
    pooled = (pooled_counts / pooled_counts.sum(axis=-1, keepdims=True)).astype(np.float32)
    models = {"context": context, "no-context": np.repeat(pooled, 2, axis=2)}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, probabilities in models.items():
        np.savez_compressed(output_dir / f"{name}-model.npz",
                            probabilities=probabilities, images=len(images))
    return models


def main():
    output = ROOT / "outputs" / "m3_results" / "context_model_comparison"
    models = train_comparison_models(ROOT / "data" / "div2k" / "pilot-train", output)
    checkpoint = ROOT / "outputs" / "m2_results" / "model.npz"

    results = {"coder": CODER}
    for name in models:
        model = output / f"{name}-model.npz"
        rows = evaluate(ROOT / "data" / "kodak", model, 75, output / f"{name}.csv")
        results[name] = summarize(rows, model.stat().st_size, include_scan_bpp=True)


    with np.load(checkpoint, allow_pickle=False) as archive:
        results["m2_checkpoint_probabilities_match_retrained"] = bool(
            np.array_equal(archive["probabilities"], models["context"])
        )
    (output / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
