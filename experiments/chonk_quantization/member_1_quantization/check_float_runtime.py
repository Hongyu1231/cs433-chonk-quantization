"""Cross-check serialized float formats with installed Torch/compressed-tensors.

CPU-only, tiny tensors: no model load, GPU allocation, server, or job submission.
Run inside the pinned serving image before a production export. This verifies
the file/codec contract, not the Chonk kernels or mixed-precision model loader.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import sys
import tempfile
from pathlib import Path

import numpy as np

from .float_formats import (
    dequantize_fp8,
    dequantize_mxfp4,
    quantize_fp8,
    quantize_mxfp4,
)
from .float_metadata import quantization_config
from .safetensors_io import SafetensorsWriter, bf16_to_f32, f32_to_bf16
from .weight_bank import write_json


def check_runtime(output: Path) -> Path:
    if output.exists():
        raise ValueError("Runtime check output already exists")
    torch = importlib.import_module("torch")
    decompress_mx_scale = importlib.import_module("compressed_tensors.compressors.mx_utils").decompress_mx_scale
    helpers = importlib.import_module("compressed_tensors.compressors.nvfp4.helpers")
    pack_fp4_to_uint8, unpack_fp4_from_uint8 = helpers.pack_fp4_to_uint8, helpers.unpack_fp4_from_uint8
    QuantizationConfig = importlib.import_module("compressed_tensors.quantization").QuantizationConfig
    safe_open = importlib.import_module("safetensors").safe_open

    torch.set_num_threads(1)
    for precision in ("fp8", "fp4"):
        QuantizationConfig.model_validate(quantization_config(precision, ["re:^example$"]))
    rng = np.random.default_rng(433)
    weight = bf16_to_f32(f32_to_bf16(rng.normal(0, 0.04, (129, 160)).astype(np.float32)))
    codes, scales = quantize_fp8(weight)
    expanded = np.repeat(np.repeat(scales, 128, axis=0), 128, axis=1)[:weight.shape[0], :weight.shape[1]]
    reference = (torch.from_numpy(weight) / torch.from_numpy(expanded)).clamp(-448, 448)
    reference = reference.to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    np.testing.assert_array_equal(codes, reference)
    native_restored = torch.from_numpy(codes).view(torch.float8_e4m3fn).float().numpy() * expanded
    np.testing.assert_array_equal(dequantize_fp8(codes, scales), native_restored)
    fp4_weight = weight[:32, :64].copy()
    fp4_weight[0, :32] = 0
    packed, mx_scales = quantize_mxfp4(fp4_weight)
    unpacked = unpack_fp4_from_uint8(torch.from_numpy(packed), 32, 64, dtype=torch.float32)
    scale_tensor = decompress_mx_scale(torch.from_numpy(mx_scales)).float().repeat_interleave(32, dim=1)
    np.testing.assert_array_equal(dequantize_mxfp4(packed, mx_scales, fp4_weight.shape), (unpacked * scale_tensor).numpy())
    levels = torch.tensor([[0, .5, 1, 1.5, 2, 3, 4, 6, -.5, -1, -1.5, -2, -3, -4, -6, 0]], dtype=torch.float32)
    expected = np.array([[0x10, 0x32, 0x54, 0x76, 0xA9, 0xCB, 0xED, 0x0F]], dtype=np.uint8)
    np.testing.assert_array_equal(pack_fp4_to_uint8(levels).numpy(), expected)
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "fp8.safetensors"
        writer = SafetensorsWriter(path, [("weight", "F8_E4M3", codes.shape), ("weight_scale", "F32", scales.shape)])
        writer.write("weight", codes)
        writer.write("weight_scale", scales)
        writer.close()
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            np.testing.assert_array_equal(handle.get_tensor("weight").view(torch.uint8).numpy(), codes)
            np.testing.assert_array_equal(handle.get_tensor("weight_scale").numpy(), scales)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {"schema_version": 1, "status": "passed",
                        "versions": {name: importlib.metadata.version(name)
                                     for name in ("torch", "compressed-tensors", "safetensors")},
                        "checks": ["metadata_schema", "fp8_bits", "fp8_reconstruction", "mxfp4_native_unpack",
                                   "mxfp4_nibble_order", "safetensors_native_read"],
                        "model_loading": "not_run", "gpu_work": False})
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        print(check_runtime(args.output))
    except (ImportError, ValueError, AssertionError, OSError) as error:
        print(f"Float runtime cross-check failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
