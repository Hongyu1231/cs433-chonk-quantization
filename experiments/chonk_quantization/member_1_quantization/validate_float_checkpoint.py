"""Validate a grouped FP8/MXFP4 artifact without loading a language model.

Checks layout, exact one-group coverage, shared-file identity, quantized hashes,
and sampled bit-exact encoding against source BF16. Runtime capabilities remain
not_run. Shared bank content hashes can be verified once, rather than 37 times.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from .export_grouped import float_layout, target_patterns, variant_spec
from .float_formats import (
    dequantize_fp8,
    dequantize_mxfp4,
    quantize_fp8,
    quantize_mxfp4,
)
from .float_metadata import quantization_config
from .safetensors_io import bf16_to_f32, file_sha256, read_array, read_header
from .weight_bank import load_bank, tensor_info, write_json


def _sample(entries: list, samples: int) -> list:
    if samples == 0 or len(entries) <= samples:
        return entries
    indices = np.linspace(0, len(entries) - 1, samples).round().astype(int)
    return [entries[index] for index in sorted(set(indices.tolist()))]


def validate_float_checkpoint(artifact_manifest: Path, output_dir: Path, samples: int = 16,
                              verify_shared_hashes: bool = False) -> Path:
    if samples < 0:
        raise ValueError("samples must be nonnegative; zero checks every tensor")
    artifact = json.loads(artifact_manifest.read_text(encoding="utf-8"))
    bank_path = Path(artifact["weight_bank"]["manifest_path"])
    bank = load_bank(bank_path)
    weights = Path(artifact["checkpoint"]["path"])
    if output_dir.exists() or output_dir.resolve().is_relative_to(weights.resolve()):
        raise ValueError("Validation output must be a new directory outside the weights")
    failures: list[str] = []

    def require(condition: bool, message: str) -> None:
        if not condition:
            failures.append(message)

    precision, group = artifact["precision"], artifact["group_id"]
    spec = variant_spec(group, precision)
    require(artifact["variant_id"] == spec["variant_id"], "Variant identity mismatch")
    require(artifact.get("status") == "unverified", "Export must not claim runtime validation")
    require(file_sha256(bank_path) == artifact["weight_bank"]["manifest_sha256"], "Bank manifest hash mismatch")
    require(file_sha256(weights / "config.json") == artifact["checkpoint"]["config_sha256"], "Config hash mismatch")
    index_path = weights / "model.safetensors.index.json"
    require(file_sha256(index_path) == artifact["checkpoint"]["index_sha256"], "Index hash mismatch")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    inventory = json.loads(Path(artifact["checkpoint"]["shards_manifest_path"]).read_text(encoding="utf-8"))
    bank_parts = {part["file"]: part for part in bank["shards"]}
    source_entries = [entry for part in bank["shards"] for entry in part["tensors"]]
    selected = [entry for entry in source_entries if group is not None and entry["group_id"] == group]
    preserved = [entry for entry in source_entries if group is None or entry["group_id"] != group]
    require(artifact["coverage"]["quantized_tensor_count"] == len(selected), "Quantized coverage count mismatch")
    require(artifact["coverage"]["copied_tensor_count"] == len(preserved), "Preserved coverage count mismatch")
    require(artifact["quantization"]["changed_group_count"] == (0 if group is None else 1), "More than one group changed")
    config = json.loads((weights / "config.json").read_text(encoding="utf-8"))
    expected_config = quantization_config(precision, target_patterns(selected)) if group is not None else None
    require(config.get("quantization_config") == expected_config, "Quantization metadata differs from the recipe")
    observed = {}
    paths = {}
    for part in inventory["shards"]:
        relative = part["file"]
        path = weights / relative
        if Path(relative).is_absolute() or path.parent.resolve() != weights.resolve():
            raise ValueError(f"Unsafe artifact shard reference: {relative}")
        require(path.stat().st_size == part["bytes"], f"Shard size mismatch: {relative}")
        if part["shared"]:
            source_part = bank_parts[part["bank_file"]]
            require(part["sha256"] == source_part["sha256"], f"Shared hash declaration differs: {relative}")
            require(path.samefile(bank_path.parent / part["bank_file"]), f"Unchanged shard is not shared: {relative}")
        if not part["shared"] or verify_shared_hashes:
            require(file_sha256(path) == part["sha256"], f"Shard hash mismatch: {relative}")
        headers, _ = read_header(path)
        for name, info in headers.items():
            require(name not in observed, f"Duplicate tensor in multiple shards: {name}")
            observed[name], paths[name] = info, path
            require(index["weight_map"].get(name) == relative, f"Index points to another shard: {name}")
    expected = {entry["name"]: (entry["dtype"], tuple(entry["shape"])) for entry in preserved}
    for entry in selected:
        expected.update({name: (dtype, shape) for name, dtype, shape in
                         float_layout(entry["name"], tuple(entry["shape"]), precision)})
    require(set(expected) == set(observed) == set(index["weight_map"]), "Tensor coverage differs from the exact one-group export")
    for name in set(expected) & set(observed):
        require((observed[name].dtype, observed[name].shape) == expected[name], f"Tensor layout mismatch: {name}")
    actual_bytes = sum(info.nbytes for info in observed.values())
    require(index["metadata"]["total_size"] == actual_bytes == artifact["weights_storage"]["representation_bytes"],
            "Logical weight byte count mismatch")
    checkpoint = Path(bank["source_checkpoint"])
    numerical = []
    for entry in _sample(selected, samples):
        shape = entry["shape"]
        matrix_shape = (shape[0], math.prod(shape[1:]))
        original = bf16_to_f32(read_array(checkpoint / entry["source_file"], tensor_info(entry))).reshape(matrix_shape)
        layout = float_layout(entry["name"], tuple(shape), precision)
        arrays = [np.asarray(read_array(paths[name], observed[name])) for name, _, _ in layout]
        if precision == "fp8":
            codes, scales = quantize_fp8(original)
            require(np.array_equal(arrays[0].reshape(matrix_shape), codes), f"FP8 code mismatch: {entry['name']}")
            require(np.array_equal(arrays[1], scales), f"FP8 scale mismatch: {entry['name']}")
            restored = dequantize_fp8(arrays[0].reshape(matrix_shape), arrays[1])
        else:
            packed, scales = quantize_mxfp4(original)
            require(np.array_equal(arrays[0], packed), f"MXFP4 packed code mismatch: {entry['name']}")
            require(np.array_equal(arrays[1], scales), f"MXFP4 scale mismatch: {entry['name']}")
            restored = dequantize_mxfp4(arrays[0], arrays[1], matrix_shape)
        require(bool(np.isfinite(restored).all()), f"Nonfinite reconstruction: {entry['name']}")
        numerical.append({"name": entry["name"], "max_abs_error": float(np.max(np.abs(restored - original)))})
    for entry in _sample(preserved, samples):
        name = entry["name"]
        original = read_array(checkpoint / entry["source_file"], tensor_info(entry))
        copied = read_array(paths[name], observed[name])
        require(np.array_equal(original, copied), f"Out-of-scope tensor changed: {name}")
    tokenizer = artifact.get("tokenizer") or {}
    if tokenizer.get("path"):
        require(file_sha256(Path(tokenizer["path"])) == tokenizer.get("sha256"), "Tokenizer hash mismatch")
    report = {"schema_version": 1, "artifact_id": artifact["artifact_id"], "variant_id": artifact["variant_id"],
              "artifact_manifest_sha256": file_sha256(artifact_manifest),
              "status": "failed" if failures else "passed", "failures": failures,
              "checks": {"structure_coverage_metadata": "failed" if failures else "passed",
                         "quantized_shard_hashes": "checked", "shared_shard_hashes": "checked" if verify_shared_hashes else "not_run",
                         "shared_file_identity": "checked", "sampled_numerics": "checked" if selected else "not_applicable",
                         "sampled_preserved_bytes": "checked", "generation": "not_run",
                         "runtime_activation_dtype": "not_run", "rolling_loglikelihood": "not_run"},
              "quantized_tensor_count": len(selected), "preserved_tensor_count": len(preserved),
              "quantized_samples": numerical, "preserved_samples": len(_sample(preserved, samples)),
              "notes": "A static pass does not validate model loading or kernels. No model was loaded."}
    output_dir.mkdir(parents=True)
    path = output_dir / "validation-report.json"
    write_json(path, report)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--verify-shared-hashes", action="store_true")
    args = parser.parse_args(argv)
    try:
        path = validate_float_checkpoint(args.artifact_manifest, args.output_dir, args.samples, args.verify_shared_hashes)
        print(path)
        return 0 if json.loads(path.read_text())["status"] == "passed" else 1
    except (ValueError, TypeError, KeyError, OSError) as error:
        print(f"Validation failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
