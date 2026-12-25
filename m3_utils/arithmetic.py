"""Arithmetic Coder."""

import itertools
import math
from bisect import bisect_right
from collections.abc import Sequence

MAGIC = b"LEC3"
# Stored in the container header: arithmetic coder, 32-bit interval, 15-bit CDF total.
CODER = "arithmetic-32b-cdf15"
TOTAL = 1 << 15
FULL = 1 << 32
HALF = FULL >> 1
QUARTER = HALF >> 1

EncoderState = tuple[int, int, int, int, int]  # low, high, pending, byte, bits
DecoderState = tuple[bytes, int, int, int, int]  # payload, position, low, high, code

#  Build a deterministic integer CDF, reserving one count per symbol
def probabilities_to_cdf(probabilities: Sequence[float]) -> tuple[int, ...]:
    values = [float(value) for value in probabilities]
    mass = math.fsum(values)
    scaled = [value / mass * (TOTAL - len(values)) for value in values]
    counts = [1 + math.floor(value) for value in scaled]
    remaining = TOTAL - sum(counts)
    order = sorted(range(len(values)), key=lambda i: (-(scaled[i] % 1), i))
    for index in order[:remaining]:
        counts[index] += 1
    return (0, *itertools.accumulate(counts))


def create_encoder() -> EncoderState:
    return 0, FULL - 1, 0, 0, 0

# Pack bits into the partial byte; return the new partial byte and full bytes.
def _write_bits(byte: int, bits: int, values: list[int]) -> tuple[int, int, bytes]:
    output = bytearray()
    for bit in values:
        byte = (byte << 1) | bit
        bits += 1
        if bits == 8:
            output.append(byte)
            byte = bits = 0
    return byte, bits, bytes(output)

# Shrink the interval [low, high] to the symbol's share of it.
def _narrow(low: int, high: int, symbol: int, cdf: tuple[int, ...]) -> tuple[int, int]:
    width = high - low + 1
    return (low + width * cdf[symbol] // cdf[-1],
            low + width * cdf[symbol + 1] // cdf[-1] - 1)

# Offset to subtract before doubling the interval, or None when done.
def _rescale_offset(low: int, high: int) -> int | None:
    if high < HALF:
        return 0
    if low >= HALF:
        return HALF
    if low >= QUARTER and high < 3 * QUARTER:
        return QUARTER
    return None

# Return new state and emitted bytes, leaving the input state unchanged.
def encode_symbol(state: EncoderState, symbol: int,
                  cdf: tuple[int, ...]) -> tuple[EncoderState, bytes]:
    low, high, pending, byte, bits = state
    low, high = _narrow(low, high, symbol, cdf)
    output = bytearray()
    while (offset := _rescale_offset(low, high)) is not None:
        if offset == QUARTER:
            # Defer the bit until the interval leaves the middle half.
            pending += 1
        else:
            bit = int(offset == HALF)
            byte, bits, chunk = _write_bits(byte, bits, [bit] + [1 - bit] * pending)
            output += chunk
            pending = 0
        low = (low - offset) << 1
        high = ((high - offset) << 1) | 1
    return (low, high, pending, byte, bits), bytes(output)

# Return the final bytes to append after all encode_symbol output chunks.
def finish_encoder(state: EncoderState) -> bytes:
    low, _, pending, byte, bits = state
    bit = int(low >= QUARTER)
    # Explicit lookahead avoids silently treating truncated input as zeros.
    byte, bits, output = _write_bits(byte, bits, [bit] + [1 - bit] * (pending + 1) + [0] * 32)
    if bits:
        output += bytes((byte << (8 - bits),))
    return output


def _read_bit(payload: bytes, position: int) -> int:
    return (payload[position >> 3] >> (7 - (position & 7))) & 1


def create_decoder(payload: bytes) -> DecoderState:
    code = 0
    for position in range(32):
        code = (code << 1) | _read_bit(payload, position)
    return payload, 32, 0, FULL - 1, code

 # Return new state and one symbol using the encoder's matching CDF.
def decode_symbol(state: DecoderState, cdf: tuple[int, ...]) -> tuple[DecoderState, int]:
    payload, position, low, high, code = state
    width = high - low + 1
    value = ((code - low + 1) * cdf[-1] - 1) // width
    symbol = bisect_right(cdf, value) - 1
    low, high = _narrow(low, high, symbol, cdf)
    while (offset := _rescale_offset(low, high)) is not None:
        code = ((code - offset) << 1) | _read_bit(payload, position)
        low = (low - offset) << 1
        high = ((high - offset) << 1) | 1
        position += 1
    return (payload, position, low, high, code), symbol
