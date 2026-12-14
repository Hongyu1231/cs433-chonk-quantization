"""Serialized metadata for the CPU-built FP8 and MXFP4 artifacts.

This module deliberately contains no quantizer or runtime-kernel code.  It keeps
the checkpoint metadata in one place so the exporter and its validator cannot
silently disagree about the representation on disk.

The contracts below follow the public ``compressed-tensors`` 0.17.0 source:

* ``FP8_BLOCK`` defines floating-point, static block quantization with a
  ``[128, 128]`` block structure:
  https://raw.githubusercontent.com/vllm-project/compressed-tensors/0.17.0/src/compressed_tensors/quantization/quant_scheme.py
* ``MXFP4A16`` defines floating-point, static group quantization with group
  size 32 and ``torch.uint8`` scales.  Its compressor uses
  ``weight_packed``/``weight_scale`` and the
  ``mxfp4-pack-quantized`` format:
  https://raw.githubusercontent.com/vllm-project/compressed-tensors/0.17.0/src/compressed_tensors/quantization/quant_scheme.py
  https://raw.githubusercontent.com/vllm-project/compressed-tensors/0.17.0/src/compressed_tensors/compressors/mxfp4/base.py
* The official safetensors Python mapping calls the serialized FP8 E4M3FN
  dtype tag ``F8_E4M3`` (not ``F8_E4M3FN``):
  https://github.com/huggingface/safetensors/blob/main/bindings/python/py_src/safetensors/torch.py

Both contracts are weight-only (BF16 activations): ``input_activations`` and
``output_activations`` are therefore ``None``.  ``quantization_config`` is a
structural compressed-tensors/vLLM contract; it does not claim that the pinned
Chonk fused-MoE kernel can consume an arbitrary independently quantized expert
subgroup.  That runtime integration remains a separate loader/kernel check.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

# safetensors uses this exact tag for torch.float8_e4m3fn.
FLOAT8_DTYPE = "F8_E4M3"

FP8_SCALE_DTYPE = "torch.float32"
MXFP4_SCALE_DTYPE = "torch.uint8"


def _canonical_precision(precision: str) -> str:
    """Return the concrete on-disk format represented by a user-facing name."""

    if not isinstance(precision, str):
        raise TypeError("precision must be a string")
    key = precision.strip().lower().replace("-", "_")
    if key in {"fp8", "float8", "float8_e4m3", "float8_e4m3fn", "fp8_block"}:
        return "fp8"
    # The project uses ``fp4`` for its agreed MXFP4 E2M1 representation.  Do
    # not confuse this with NVFP4: NVFP4 has a different scale contract.
    if key in {"fp4", "mxfp4", "mxfp4_a16", "mxfp4a16", "mxfp4_e2m1"}:
        return "mxfp4"
    if key in {"nvfp4", "nvfp4_a16", "nvfp4a16"}:
        raise ValueError("NVFP4 is not supported by this MXFP4 metadata factory")
    raise ValueError(f"Unsupported floating precision: {precision!r}")


def _selectors(values: Iterable[str] | str | None, name: str) -> list[str]:
    """Normalize selector input while preserving each serialized string verbatim."""

    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    result = list(values)
    if not all(isinstance(value, str) and value for value in result):
        raise ValueError(f"{name} must contain non-empty strings")
    return result


def _weights(precision: str) -> tuple[str, dict[str, Any]]:
    """Return the top-level format and its compressed-tensors weight arguments."""

    if precision == "fp8":
        # v0.17.0's FP8_BLOCK preset also defines dynamic FP8 activations.  This
        # project intentionally omits those activations for a W8A16/BF16 run.
        return "float-quantized", {
            "num_bits": 8,
            "type": "float",
            "symmetric": True,
            "strategy": "block",
            "group_size": None,
            "block_structure": [128, 128],
            "dynamic": False,
            "actorder": None,
            "scale_dtype": FP8_SCALE_DTYPE,
            "zp_dtype": None,
            "observer": "memoryless_minmax",
            "observer_kwargs": {},
        }
    # MXFP4A16 in compressed-tensors 0.17.0.  A symmetric float-4 scheme
    # serializes zp_dtype as null; the preset's internal uint8 fallback is not a
    # zero-point tensor and must not be advertised as one.
    return "mxfp4-pack-quantized", {
        "num_bits": 4,
        "type": "float",
        "symmetric": True,
        "strategy": "group",
        "group_size": 32,
        "block_structure": None,
        "dynamic": False,
        "actorder": None,
        "scale_dtype": MXFP4_SCALE_DTYPE,
        "zp_dtype": None,
        "observer": "memoryless_minmax",
        "observer_kwargs": {},
    }


def quantization_config(
    precision: str,
    targets: Iterable[str] | str,
    ignore: Iterable[str] | str | None = (),
) -> dict[str, Any]:
    """Build a compressed-tensors config for one floating-point target group.

    ``targets`` and ``ignore`` are serialized exactly as supplied.  Callers
    should pass complete HF module selectors (for example ``re:^model...$``),
    rather than relying on this helper to reinterpret a prefix.  The returned
    dictionary is fresh on every call and is safe for a caller to mutate.

    The resulting artifact names are:

    * FP8: ``<module>.weight`` with safetensors ``F8_E4M3`` and
      ``<module>.weight_scale`` as FP32 block scales for 128x128 blocks.
    * MXFP4: ``<module>.weight_packed`` as two E2M1 nibbles per U8 byte and
      ``<module>.weight_scale`` as U8 E8M0 scales for groups of 32.
    """

    canonical = _canonical_precision(precision)
    target_list = _selectors(targets, "targets")
    if not target_list:
        raise ValueError("targets must contain at least one selector")
    ignore_list = _selectors(ignore, "ignore")
    format_name, weights = _weights(canonical)
    group = {
        "targets": target_list,
        "weights": weights,
        "input_activations": None,
        "output_activations": None,
        "format": format_name,
    }
    return {
        "quant_method": "compressed-tensors",
        "format": format_name,
        "quantization_status": "compressed",
        "config_groups": {"group_0": group},
        "ignore": ignore_list,
        "kv_cache_scheme": None,
        "global_compression_ratio": None,
    }


def tensor_layout(
    precision: str,
    module: str,
    shape: Iterable[int],
) -> list[tuple[str, str, tuple[int, ...]]]:
    """Return the serialized tensor names, dtypes, and shapes for one weight.

    The exporter represents a source tensor as a row-major matrix with
    ``rows = shape[0]`` and ``cols = product(shape[1:])``.  This preserves the
    existing Chonk bank convention for expert tensors while also handling an
    ordinary two-dimensional linear weight.  ``module`` may be either a full
    ``...weight`` tensor name or its module prefix.
    """

    canonical = _canonical_precision(precision)
    if not isinstance(module, str) or not module.strip():
        raise ValueError("module must be a non-empty string")
    source_name = module if module.endswith(".weight") else f"{module}.weight"
    dimensions = tuple(shape)
    if not dimensions or not all(isinstance(value, int) and value > 0 for value in dimensions):
        raise ValueError("shape must contain positive integer dimensions")
    rows = dimensions[0]
    cols = math.prod(dimensions[1:]) if len(dimensions) > 1 else 1
    prefix = source_name.removesuffix(".weight")
    if canonical == "fp8":
        return [
            (source_name, FLOAT8_DTYPE, dimensions),
            (f"{prefix}.weight_scale", "F32", ((rows + 127) // 128, (cols + 127) // 128)),
        ]
    return [
        (f"{prefix}.weight_packed", "U8", (rows, (cols + 1) // 2)),
        (f"{prefix}.weight_scale", "U8", (rows, (cols + 31) // 32)),
    ]


__all__ = [
    "FLOAT8_DTYPE",
    "FP8_SCALE_DTYPE",
    "MXFP4_SCALE_DTYPE",
    "quantization_config",
    "tensor_layout",
]
