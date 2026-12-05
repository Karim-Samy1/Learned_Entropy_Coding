"""M2: Context model training for learned entropy coding of JPEG coefficients."""

import tempfile
from pathlib import Path

from m1_utils.baseline import images_in, make_jpeg
from m1_utils.context_model import train

## Train the context model on a set of JPEGs and save the learned distributions.
def training(input_dir, model_path, quality=75, limit=None):

    print(f"Starting training on {input_dir} at quality {quality}...", flush=True)

    paths = images_in(input_dir)
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be positive")
        paths = paths[:limit]
    with tempfile.TemporaryDirectory() as directory:
        jpeg_paths = []
        for index, image in enumerate(paths):
            jpeg = Path(directory) / f"{index}.jpg"
            make_jpeg(image, jpeg, quality)
            jpeg_paths.append(jpeg)
        count = train(jpeg_paths, model_path)
    print(f"Trained on {count} images at quality {quality}: {model_path}")
