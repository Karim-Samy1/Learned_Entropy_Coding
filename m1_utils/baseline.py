"""M1: create the fixed JPEG baseline and expose its quantized DCT coefficients."""

from pathlib import Path

import jpeglib          # access quantized JPEG coefficients and metadata directly.
import numpy as np      # store coefficient arrays and save the NPZ archive.
from PIL import Image   # read source images and create JPEG baselines.

EXTENSIONS = {".png", ".jpg", ".jpeg"}


def images_in(directory):
    """Return supported image paths in sorted order or reject an empty input."""
    paths = sorted(path for path in Path(directory).rglob("*") if path.suffix.lower() in EXTENSIONS)
    if not paths:
        raise ValueError(f"No images found in {directory}")
    return paths

# Write an RGB, baseline JPEG using the chosen quality factor.
def make_jpeg(image_path, jpeg_path, quality):
    if not 1 <= quality <= 100:
        raise ValueError("JPEG quality must be between 1 and 100")
    # Pillow/libjpeg performs the JPEG DCT and lossy quantization
    with Image.open(image_path) as image:
        image.convert("RGB").save(jpeg_path, "JPEG", quality=quality, subsampling=2, optimize=False, progressive=False)


# Returns the coefficient arrays of the JPEG file at `path`
def read_coefficients(path):
    jpeg = jpeglib.read_dct(str(path))
    arrays = [jpeg.Y.copy()]
    if jpeg.num_components == 3:
        arrays.extend([jpeg.Cb.copy(), jpeg.Cr.copy()])
    return jpeg, arrays

# Write the coefficient arrays into a compressed NPZ file at `output_path`
def extract_coefficients(jpeg_path, output_path):
    jpeg, arrays = read_coefficients(jpeg_path)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **{f"component_{index}": array for index, array in enumerate(arrays)},
                        quantization=jpeg.qt, sampling=jpeg.samp_factor)
    print(f"Saved {len(arrays)} coefficient arrays to {destination}")
