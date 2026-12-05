"""M1: Learned context model for coefficient stream"""

import hashlib
import json
import struct
from pathlib import Path

import constriction     # Shared categorical models and reversible range coding.
import numpy as np      # Count symbols, normalize probabilities and manipulate arrays.

import jpeglib  # Reconstruct a JPEG from the decoded DCT coefficients.
from m1_utils.baseline import read_coefficients

LIMIT = 127
ESCAPE = 255
MAGIC = b"LEC1"


# Train a model from the JPEG coefficients of the given paths, and save it to model_path.
def train(paths, model_path):
    counts = np.ones((3, 64, 2, 256), dtype=np.float64)
    images = 0
    # Loop over each training image, read its coefficients, and update the counts for each component, frequency, and context.
    for path in paths:
        _, arrays = read_coefficients(path)
        for component, array in enumerate(arrays):
            # Each row represents one 8x8 block in natural DCT coefficient order.
            blocks = array.reshape(-1, 64).astype(np.int32)
            for frequency in range(64):
                values = blocks[:, frequency]
                contexts = np.r_[0, (values[:-1] != 0).astype(np.int32)]
                # Symbols 0..254 represent -127..127; 255 signals an escape.
                symbols = np.where(np.abs(values) <= LIMIT, values + LIMIT, ESCAPE)
                np.add.at(counts[component, frequency], (contexts, symbols), 1)
        images += 1
    if not images:
        raise ValueError("No training images found")
    # p(s|c)=(N(c,s)+1)/(N(c)+256).
    probabilities = (counts / counts.sum(axis=-1, keepdims=True)).astype(np.float32)
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    # Quality, input paths and library versions must be recorded outside this checkpoint.
    np.savez_compressed(model_path, probabilities=probabilities, images=images)
    return images

# Validate the checkpoint and construct identical encoder/decoder models.
def load_model(path):
    with np.load(path, allow_pickle=False) as archive:
        probabilities = archive["probabilities"]
    # Encoder and decoder construct the same categorical model for every context.
    models = [[[constriction.stream.model.Categorical(probabilities[c, f, s], perfect=False)
                for s in range(2)] for f in range(64)] for c in range(3)]
    uniform = constriction.stream.model.Categorical(np.ones(256, dtype=np.float32), perfect=False)
    return models, uniform

# Encodes the coefficient arrays using the provided models and returns the encoded payload as bytes.
def encode_coefficients(arrays, models, uniform):
    encoder = constriction.stream.queue.RangeEncoder()
    for component, array in enumerate(arrays):
        blocks = array.reshape(-1, 64)
        for frequency in range(64):
            # The first block has no predecessor, so its context starts at zero.
            previous = 0
            for coefficient in blocks[:, frequency]:
                value = int(coefficient)
                symbol = value + LIMIT if abs(value) <= LIMIT else ESCAPE
                encoder.encode(symbol, models[component][frequency][previous])
                if symbol == ESCAPE:
                    # Two's complement: -128 & 0xFFFF = 65408 = 0xFF80.
                    # Encode high and low bytes with uniform 256-symbol models;
                    # this escape scheme is project-defined, not a JPEG symbol.
                    unsigned = value & 0xFFFF
                    encoder.encode(unsigned >> 8, uniform)
                    encoder.encode(unsigned & 255, uniform)
                previous = int(value != 0)
    # Store constriction's 32-bit words in fixed byte order; padding is
    # included in measured payload bytes (see REFERENCES.md, section 4).
    return encoder.get_compressed().astype("<u4").tobytes()

# Decode the payload and return the reconstructed coefficient arrays.
def decode_coefficients(payload, shapes, models, uniform):
    if len(payload) % 4:
        raise ValueError("Invalid range-coded payload length")
    words = np.frombuffer(payload, dtype="<u4").astype(np.uint32)
    decoder = constriction.stream.queue.RangeDecoder(words)
    arrays = []
    for component, shape in enumerate(shapes):
        blocks = np.zeros((shape[0] * shape[1], 64), dtype=np.int16)
        for frequency in range(64):
            previous = 0
            for block in range(len(blocks)):
                symbol = decoder.decode(models[component][frequency][previous])
                if symbol == ESCAPE:
                    value = (decoder.decode(uniform) << 8) | decoder.decode(uniform)
                    # Reverse two's complement: 0xFF80 - 2**16 = -128.
                    value = value - 65536 if value >= 32768 else value
                else:
                    value = symbol - LIMIT
                blocks[block, frequency] = value
                previous = int(value != 0)
        arrays.append(blocks.reshape(shape))
    return arrays

# Hash the coefficient arrays as little-endian int16, in component order.
def coefficients_hash(arrays):
    digest = hashlib.sha256()
    for array in arrays:
        # Normalize byte order so equivalent coefficient arrays hash consistently.
        digest.update(np.asarray(array, dtype="<i2").tobytes())
    return digest.hexdigest()

# Encode the JPEG coefficients into a custom LEC container
def encode(jpeg_path, model_path, output_path):
    jpeg, arrays = read_coefficients(jpeg_path)
    models, uniform = load_model(model_path)
    payload = encode_coefficients(arrays, models, uniform)
    metadata = {
        "height": jpeg.height, "width": jpeg.width,
        "shapes": [list(array.shape) for array in arrays],
        "qt": jpeg.qt.tolist(), "quant_tbl_no": jpeg.quant_tbl_no.tolist(),
        "sampling": np.asarray(jpeg.samp_factor).tolist(),
        "model_sha256": hashlib.sha256(Path(model_path).read_bytes()).hexdigest(),
        "coefficients_sha256": coefficients_hash(arrays),
    }
    header = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Layout: magic, four-byte header length, JSON metadata, then coded words.
    output.write_bytes(MAGIC + struct.pack(">I", len(header)) + header + payload)
    return len(payload)

# Decode the LEC container, validate the model and coefficients, 
# and generate a JPEG from the recovered DCT coefficients.
def decode(input_path, model_path, output_jpeg):
    data = Path(input_path).read_bytes()
    if len(data) < 8 or data[:4] != MAGIC:
        raise ValueError("Invalid LEC file")
    length = struct.unpack(">I", data[4:8])[0]
    if length > len(data) - 8:
        raise ValueError("Truncated LEC header")
    metadata = json.loads(data[8:8 + length])
    # The exact checkpoint and recovered coefficient bytes are required for a valid decode.
    # These hashes detect mismatches; they do not authenticate an untrusted container.
    if hashlib.sha256(Path(model_path).read_bytes()).hexdigest() != metadata["model_sha256"]:
        raise ValueError("The supplied model does not match the encoded file")
    models, uniform = load_model(model_path)
    arrays = decode_coefficients(data[8 + length:], metadata["shapes"], models, uniform)
    if coefficients_hash(arrays) != metadata["coefficients_sha256"]:
        raise ValueError("Decoded coefficient checksum mismatch")
    # Student C: identical coefficients and quantization make this a matched-quality test.
    kwargs = {"qt": np.array(metadata["qt"], dtype=np.uint16),
              "quant_tbl_no": np.array(metadata["quant_tbl_no"], dtype=np.int32)}
    jpeg = jpeglib.from_dct(*arrays, **kwargs)
    jpeg.height, jpeg.width = metadata["height"], metadata["width"]
    jpeg.samp_factor = np.array(metadata["sampling"], dtype=np.int32)
    Path(output_jpeg).parent.mkdir(parents=True, exist_ok=True)
    jpeg.write_dct(str(output_jpeg))
    return arrays