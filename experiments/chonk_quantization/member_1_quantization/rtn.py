"""Symmetric round-to-nearest (RTN) weight quantization in compressed-tensors layout.

Data-free W8A16 / W4A16: no calibration, so every routed expert is quantized
identically regardless of how often the router selects it. The packed layout is
compressed-tensors ``pack-quantized`` (what vLLM's WNA16/Marlin loader reads):

* signed integers are offset by ``2**(bits-1)`` to unsigned codes;
* ``32 // bits`` consecutive input-dimension codes form one int32, code ``j``
  shifted left by ``j * bits``;
* ``weight_scale`` is ``[out, in // group_size]`` (or ``[out, 1]`` per channel)
  in the model's BF16 dtype; ``weight_shape`` is the unpacked ``[out, in]``.

Scales are rounded to BF16 *before* the codes are chosen, so the stored
``code * scale`` is exactly what the loader dequantizes. With scale
``absmax / qmax`` no value is clipped and the per-element error is at most
``scale / 2``; the validator checks that bound against the source weights.
"""

from __future__ import annotations

import numpy as np

from .safetensors_io import bf16_to_f32, f32_to_bf16

QMAX = {4: 7, 8: 127}


def _groups(cols: int, group_size: int | None) -> int:
    if group_size is None:
        return 1
    if cols % group_size:
        raise ValueError(f"input dimension {cols} is not divisible by group size {group_size}")
    return cols // group_size


def quantize(
    weight: np.ndarray, bits: int, group_size: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a float32 ``[out, in]`` matrix.

    Returns ``(codes int8 [out, in], scale_bf16_bits uint16 [out, groups])``.
    ``group_size=None`` means one scale per output channel.
    """
    if bits not in QMAX:
        raise ValueError(f"unsupported bit width {bits}")
    rows, cols = weight.shape
    groups = _groups(cols, group_size)
    grouped = weight.reshape(rows, groups, cols // groups).astype(np.float32, copy=False)
    if not np.isfinite(grouped).all():
        raise ValueError("weight contains non-finite values")
    absmax = np.abs(grouped).max(axis=2)
    scale_bits = f32_to_bf16(np.where(absmax > 0, absmax / QMAX[bits], 1.0))
    scale = bf16_to_f32(scale_bits)
    codes = np.rint(grouped / scale[:, :, None])
    # BF16 rounding of the scale may push one value just past qmax; clamp it.
    codes = np.clip(codes, -QMAX[bits] - 1, QMAX[bits]).astype(np.int8)
    return codes.reshape(rows, cols), scale_bits


def dequantize(codes: np.ndarray, scale_bits: np.ndarray) -> np.ndarray:
    rows, cols = codes.shape
    groups = scale_bits.shape[1]
    scale = bf16_to_f32(scale_bits)
    return (codes.reshape(rows, groups, cols // groups) * scale[:, :, None]).reshape(rows, cols)


def packed_cols(cols: int, bits: int) -> int:
    factor = 32 // bits
    return -(-cols // factor)


def pack_int32(codes: np.ndarray, bits: int) -> np.ndarray:
    """Pack signed codes ``[out, in]`` into int32 ``[out, ceil(in / (32 / bits))]``."""
    factor = 32 // bits
    rows, cols = codes.shape
    unsigned = (codes.astype(np.int16) + (1 << (bits - 1))).astype(np.uint32)
    padded = np.zeros((rows, packed_cols(cols, bits) * factor), dtype=np.uint32)
    padded[:, :cols] = unsigned
    lanes = padded.reshape(rows, -1, factor)
    packed = np.zeros(lanes.shape[:2], dtype=np.uint32)
    for lane in range(factor):
        packed |= np.left_shift(lanes[:, :, lane], np.uint32(lane * bits))
    return packed.view(np.dtype(np.int32))


def unpack_int32(packed: np.ndarray, bits: int, cols: int) -> np.ndarray:
    factor = 32 // bits
    raw = np.ascontiguousarray(packed).view(np.dtype(np.uint32))
    shifts = (np.arange(factor, dtype=np.uint32) * np.uint32(bits))[None, None, :]
    lanes = np.right_shift(raw[:, :, None], shifts) & np.uint32((1 << bits) - 1)
    unsigned = lanes.reshape(raw.shape[0], -1)[:, :cols]
    return (unsigned.astype(np.int16) - (1 << (bits - 1))).astype(np.int8)
