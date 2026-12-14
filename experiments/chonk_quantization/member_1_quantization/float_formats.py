"""CPU reference codecs for the FP8 and MXFP4 export formats.

The exporter keeps the quantized payload separate from the model-loader
adapter.  This module consequently contains only deterministic, NumPy-only
encoding/decoding of two-dimensional ``[out, in]`` matrices:

* FP8 E4M3FN uses one FP32 abs-max scale per 128 x 128 block.  The scale is
  ``max(abs(block)) / 448`` and the FP8 payload is stored as its raw 8-bit
  encoding.
* MXFP4 uses E2M1 values in groups of 32 input elements.  Each group stores
  one OCP E8M0 power-of-two scale and two 4-bit values per byte.

The functions deliberately do not depend on Torch, CUDA, or a particular
loader.  Callers that quantize convolution kernels should flatten their
logical ``[C, 1, K]`` tensor to ``[C, K]`` before calling these codecs and
record the original shape in their artifact metadata.
"""

from __future__ import annotations

import numpy as np

FP8_BLOCK_SIZE = 128
FP8_MAX_FINITE = np.float32(448.0)
MXFP4_BLOCK_SIZE = 32

_FP8_MAGNITUDES = np.empty(0x7F, dtype=np.float64)
for _code in range(_FP8_MAGNITUDES.size):
    _exponent = _code >> 3
    _mantissa = _code & 0x7
    if _exponent == 0:
        _FP8_MAGNITUDES[_code] = _mantissa * 2.0 ** -9
    else:
        _FP8_MAGNITUDES[_code] = (1.0 + _mantissa / 8.0) * 2.0 ** (_exponent - 7)

_MXFP4_MAGNITUDES = np.array((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), dtype=np.float64)
_FP8_MIN_SUBNORMAL = np.nextafter(np.float32(0.0), np.float32(1.0))

__all__ = [
    "FP8_BLOCK_SIZE",
    "FP8_MAX_FINITE",
    "MXFP4_BLOCK_SIZE",
    "dequantize_fp8",
    "dequantize_mxfp4",
    "quantize_fp8",
    "quantize_mxfp4",
]


def _as_float32_matrix(weight: np.ndarray, name: str = "weight") -> np.ndarray:
    """Return a finite float32 matrix, rejecting malformed input early."""

    values = np.asarray(weight)
    if values.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional [out, in] matrix")
    if not np.issubdtype(values.dtype, np.number) or np.issubdtype(values.dtype, np.complexfloating):
        raise TypeError(f"{name} must have a numeric dtype")
    # Check after conversion as a finite float64 can overflow when the codec's
    # storage/compute dtype is float32.
    values = values.astype(np.float32, copy=False)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite values")
    return values


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _encode_fp8_e4m3fn(values: np.ndarray) -> np.ndarray:
    """Encode finite real values to raw E4M3FN bytes using ties-to-even."""

    values64 = np.asarray(values, dtype=np.float64)
    magnitudes = np.abs(values64)
    flat = magnitudes.reshape(-1)
    upper = np.searchsorted(_FP8_MAGNITUDES, flat, side="left")
    upper = np.minimum(upper, _FP8_MAGNITUDES.size - 1)
    lower = np.maximum(upper - 1, 0)
    lower_value = _FP8_MAGNITUDES[lower]
    upper_value = _FP8_MAGNITUDES[upper]
    lower_distance = flat - lower_value
    upper_distance = upper_value - flat

    # A midpoint chooses the candidate whose encoded low bit is even.  The
    # magnitude table is indexed by the raw positive FP8 code, so this is the
    # IEEE ties-to-even rule even at exponent boundaries.
    choose_upper = upper_distance < lower_distance
    ties = upper_distance == lower_distance
    choose_upper[ties] = (upper[ties] & 1) == 0
    selected = np.where(choose_upper, upper, lower).astype(np.uint8)
    selected = selected.reshape(values64.shape)
    sign = (np.signbit(values64).astype(np.uint8) << 7)
    return selected | sign


def _decode_fp8_e4m3fn(codes: np.ndarray) -> np.ndarray:
    """Decode raw E4M3FN bytes; the reserved 0x7f magnitude becomes NaN."""

    raw = np.asarray(codes, dtype=np.uint8)
    magnitude_codes = raw & np.uint8(0x7F)
    decoded = np.empty(raw.shape, dtype=np.float64)
    valid = magnitude_codes != np.uint8(0x7F)
    decoded[valid] = _FP8_MAGNITUDES[magnitude_codes[valid]]
    decoded[~valid] = np.nan
    return np.copysign(decoded, np.where((raw & np.uint8(0x80)) != 0, -1.0, 1.0))


def quantize_fp8(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a finite ``[out, in]`` matrix to block-scaled E4M3FN.

    Returns ``(codes, scales)`` where ``codes`` is a uint8 array with the same
    shape as ``weight`` and ``scales`` is float32 with shape
    ``(ceil(out / 128), ceil(in / 128))``.  Edge blocks are quantized using
    only their valid elements.  An all-zero block uses scale 1.0 so that the
    codec never divides by zero; this does not change its decoded values.
    """

    values = _as_float32_matrix(weight)
    rows, cols = values.shape
    scale_rows = _ceil_div(rows, FP8_BLOCK_SIZE)
    scale_cols = _ceil_div(cols, FP8_BLOCK_SIZE)
    codes = np.zeros((rows, cols), dtype=np.uint8)
    scales = np.empty((scale_rows, scale_cols), dtype=np.float32)

    for block_row in range(scale_rows):
        row_start = block_row * FP8_BLOCK_SIZE
        row_end = min(row_start + FP8_BLOCK_SIZE, rows)
        for block_col in range(scale_cols):
            col_start = block_col * FP8_BLOCK_SIZE
            col_end = min(col_start + FP8_BLOCK_SIZE, cols)
            block = values[row_start:row_end, col_start:col_end]
            max_abs = float(np.max(np.abs(block))) if block.size else 0.0
            if max_abs == 0.0:
                scale = np.float32(1.0)
            else:
                scale = np.float32(max_abs / float(FP8_MAX_FINITE))
                # A float32 input cannot normally hit this path, but retaining
                # the smallest subnormal makes the behavior safe for callers
                # that pass a value produced by an unusual cast pipeline.
                if scale == 0.0:
                    scale = _FP8_MIN_SUBNORMAL
            scales[block_row, block_col] = scale
            codes[row_start:row_end, col_start:col_end] = _encode_fp8_e4m3fn(
                # Match framework quantization: normalize in FP32 before the
                # FP8 conversion. FP64 division can cross an FP32 midpoint.
                block / scale
            )
    return codes, scales


def dequantize_fp8(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Decode a block-scaled E4M3FN matrix to float32."""

    raw = np.asarray(codes)
    if raw.ndim != 2:
        raise ValueError("codes must be a two-dimensional matrix")
    if not np.issubdtype(raw.dtype, np.integer):
        raise TypeError("codes must have an integer dtype")
    if np.any((raw < 0) | (raw > 255)):
        raise ValueError("codes must fit in uint8")
    raw = raw.astype(np.uint8, copy=False)

    scale_values = np.asarray(scales, dtype=np.float32)
    if scale_values.ndim != 2:
        raise ValueError("scales must be a two-dimensional matrix")
    expected = (_ceil_div(raw.shape[0], FP8_BLOCK_SIZE), _ceil_div(raw.shape[1], FP8_BLOCK_SIZE))
    if scale_values.shape != expected:
        raise ValueError(f"scales have shape {scale_values.shape}; expected {expected}")
    if not np.isfinite(scale_values).all() or np.any(scale_values < 0):
        raise ValueError("scales must be finite and non-negative")

    decoded = _decode_fp8_e4m3fn(raw)
    if raw.size:
        full_scales = np.repeat(np.repeat(scale_values, FP8_BLOCK_SIZE, axis=0), FP8_BLOCK_SIZE, axis=1)
        decoded *= full_scales[: raw.shape[0], : raw.shape[1]]
    return decoded.astype(np.float32)


def _mxfp4_scale_exponent(max_abs: np.ndarray) -> np.ndarray:
    """Return the OCP MXFP E8M0 exponent for each group maximum.

    The bit operation is the reference OCP round-to-nearest-even operation
    used by the pinned vLLM MXFP4 implementation: round the float32 maximum to
    a power of two, then choose ``power / 4`` as the E2M1 scale.
    """

    maxima = np.asarray(max_abs, dtype=np.float32)
    bits = maxima.view(np.uint32)
    rounded_bits = (
        (bits.astype(np.uint64) + np.uint64(0x00200000)) & np.uint64(0x7F800000)
    ).astype(np.uint32)
    rounded_power = rounded_bits.view(np.float32)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        safe_power = np.where(rounded_power == 0.0, np.float32(2.0**-126), rounded_power)
        exponent = np.floor(np.log2(safe_power.astype(np.float64))) - 2.0
    return np.clip(exponent, -127, 127).astype(np.int16)


def _encode_mxfp4(values: np.ndarray) -> np.ndarray:
    """Encode finite values already divided by their group scale."""

    values64 = np.asarray(values, dtype=np.float64)
    magnitude = np.abs(values64).reshape(-1)
    upper = np.searchsorted(_MXFP4_MAGNITUDES, magnitude, side="left")
    upper = np.minimum(upper, _MXFP4_MAGNITUDES.size - 1)
    lower = np.maximum(upper - 1, 0)
    lower_distance = magnitude - _MXFP4_MAGNITUDES[lower]
    upper_distance = _MXFP4_MAGNITUDES[upper] - magnitude
    choose_upper = upper_distance < lower_distance
    ties = upper_distance == lower_distance
    choose_upper[ties] = (upper[ties] & 1) == 0
    selected = np.where(choose_upper, upper, lower).astype(np.uint8).reshape(values64.shape)
    return selected | (np.signbit(values64).astype(np.uint8) << 3)


def _decode_mxfp4_codes(codes: np.ndarray) -> np.ndarray:
    raw = np.asarray(codes, dtype=np.uint8)
    magnitude = _MXFP4_MAGNITUDES[raw & np.uint8(0x7)]
    return np.copysign(magnitude, np.where((raw & np.uint8(0x8)) != 0, -1.0, 1.0))


def quantize_mxfp4(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a finite ``[out, in]`` matrix to packed OCP MXFP4.

    The returned packed values have shape ``[out, ceil(in / 2)]`` and the E8M0
    scales have shape ``[out, ceil(in / 32)]``.  The final group is logically
    padded with zero values, while the caller retains the original matrix
    shape for decoding.  The first element in a packed byte occupies its low
    nibble, matching the pinned vLLM layout.
    """

    values = _as_float32_matrix(weight)
    rows, cols = values.shape
    packed_cols = _ceil_div(cols, 2)
    scale_cols = _ceil_div(cols, MXFP4_BLOCK_SIZE)
    packed = np.zeros((rows, packed_cols), dtype=np.uint8)
    scales = np.zeros((rows, scale_cols), dtype=np.uint8)

    # A Chonk checkpoint has many rows and groups.  Quantizing one row/group
    # at a time makes the Python loop dominate export time, so process a small
    # row tile and vectorize both the scale reduction and E2M1 conversion.  A
    # tile of 128 rows keeps the temporary float64 normalized values bounded
    # without changing the block boundaries or the serialized layout.
    if rows and scale_cols:
        padded_cols = scale_cols * MXFP4_BLOCK_SIZE
        for row_start in range(0, rows, FP8_BLOCK_SIZE):
            row_end = min(row_start + FP8_BLOCK_SIZE, rows)
            tile_rows = row_end - row_start
            padded = np.zeros((tile_rows, padded_cols), dtype=np.float32)
            padded[:, :cols] = values[row_start:row_end]
            grouped = padded.reshape(tile_rows, scale_cols, MXFP4_BLOCK_SIZE)
            max_abs = np.max(np.abs(grouped), axis=2)
            exponents = _mxfp4_scale_exponent(max_abs)
            # E8M0 stores the biased exponent.  -127 is represented by byte 0;
            # byte 255 is reserved, so the reference implementation clamps at
            # +127 (byte 254).
            scales[row_start:row_end] = (exponents + 127).astype(np.uint8)

            dequant_scales = np.ldexp(np.ones(exponents.shape, dtype=np.float64), exponents)
            normalized = grouped.astype(np.float64) / dequant_scales[:, :, None]
            encoded = _encode_mxfp4(normalized)
            packed_tile = encoded[..., 0::2] | (encoded[..., 1::2] << 4)
            packed[row_start:row_end] = packed_tile.reshape(tile_rows, -1)[:, :packed_cols]
    return packed, scales


def dequantize_mxfp4(
    packed: np.ndarray, scales: np.ndarray, shape: tuple[int, int] | list[int]
) -> np.ndarray:
    """Decode packed MXFP4 values to a float32 matrix of ``shape``."""

    logical_shape = tuple(int(dim) for dim in shape)
    if len(logical_shape) != 2 or any(dim < 0 for dim in logical_shape):
        raise ValueError("shape must be a pair of non-negative dimensions")
    rows, cols = logical_shape

    packed_values = np.asarray(packed)
    if packed_values.ndim != 2:
        raise ValueError("packed must be a two-dimensional matrix")
    if not np.issubdtype(packed_values.dtype, np.integer):
        raise TypeError("packed must have an integer dtype")
    if np.any((packed_values < 0) | (packed_values > 255)):
        raise ValueError("packed values must fit in uint8")
    packed_values = packed_values.astype(np.uint8, copy=False)
    expected_packed = (rows, _ceil_div(cols, 2))
    if packed_values.shape != expected_packed:
        raise ValueError(f"packed has shape {packed_values.shape}; expected {expected_packed}")

    scale_values = np.asarray(scales)
    if scale_values.ndim != 2:
        raise ValueError("scales must be a two-dimensional matrix")
    if not np.issubdtype(scale_values.dtype, np.integer):
        raise TypeError("scales must have an integer dtype")
    if np.any((scale_values < 0) | (scale_values > 254)):
        raise ValueError("E8M0 scales must be in the range 0..254")
    scale_values = scale_values.astype(np.uint8, copy=False)
    expected_scales = (rows, _ceil_div(cols, MXFP4_BLOCK_SIZE))
    if scale_values.shape != expected_scales:
        raise ValueError(f"scales have shape {scale_values.shape}; expected {expected_scales}")

    unpacked_cols = packed_values.shape[1] * 2
    unpacked = np.empty((rows, unpacked_cols), dtype=np.float64)
    unpacked[:, 0::2] = _decode_mxfp4_codes(packed_values & np.uint8(0x0F))
    unpacked[:, 1::2] = _decode_mxfp4_codes(packed_values >> np.uint8(4))
    if unpacked_cols:
        exponents = scale_values.astype(np.int16) - 127
        dequant_scales = np.ldexp(np.ones(exponents.shape, dtype=np.float64), exponents)
        full_scales = np.repeat(dequant_scales, MXFP4_BLOCK_SIZE, axis=1)
        unpacked *= full_scales[:, :unpacked_cols]
    return unpacked[:, :cols].astype(np.float32)
