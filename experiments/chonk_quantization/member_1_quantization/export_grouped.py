"""Member 1's immutable, shared-storage export of the confirmed 37 variants.

The commands plan, build a BF16 weight bank, or export real compressed weights.
They never submit jobs or claim that a compressed artifact has passed loading.
FP4 means MXFP4 E2M1 with E8M0 scales; FP8 means scaled E4M3FN.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ..weight_groups import GROUPS, get_group
from .float_formats import (
    dequantize_fp8,
    dequantize_mxfp4,
    quantize_fp8,
    quantize_mxfp4,
)
from .float_metadata import FLOAT8_DTYPE, quantization_config, tensor_layout
from .safetensors_io import (
    SafetensorsWriter,
    bf16_to_f32,
    file_sha256,
    read_array,
    read_header,
)
from .weight_bank import (
    build_bank,
    copy_metadata,
    inspect_source,
    link_file,
    load_bank,
    source_plan,
    verify_bank,
    write_json,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "grouped_fp"
INDEX_NAME = "model.safetensors.index.json"


def exporter_sha256() -> str:
    digest = hashlib.sha256()
    for path in [Path(__file__), Path(__file__).with_name("float_formats.py"),
                 Path(__file__).with_name("float_metadata.py"), Path(__file__).with_name("weight_bank.py"),
                 Path(__file__).with_name("safetensors_io.py"), Path(__file__).parents[1] / "weight_groups.py"]:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def variant_spec(group_id: str | None, precision: str) -> dict:
    if precision not in {"bf16", "fp8", "fp4"}:
        raise ValueError("precision must be bf16, fp8 or fp4")
    if (precision == "bf16") != (group_id is None):
        raise ValueError("Only the BF16 baseline has no weight group")
    if group_id is not None:
        get_group(group_id)
    variant_id = "baseline-bf16" if group_id is None else f"{group_id}-{precision}"
    path = CONFIG_DIR / f"{variant_id}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data.get("variant_id"), data.get("group_id"), data.get("precision")) != (variant_id, group_id, precision):
        raise ValueError(f"Invalid committed variant spec: {path}")
    return data


def _matrix_shape(shape: tuple[int, ...] | list[int]) -> tuple[int, int]:
    return shape[0], math.prod(shape[1:])


def float_layout(name: str, shape: tuple[int, ...], precision: str) -> list[tuple[str, str, tuple[int, ...]]]:
    if precision not in {"fp8", "fp4"}:
        raise ValueError(f"Unsupported compressed precision {precision}")
    return tensor_layout(precision, name, shape)


def _quantize_part(args: tuple[str, str, str]) -> dict:
    source_name, target_name, precision = args
    source, target = Path(source_name), Path(target_name)
    headers, _ = read_header(source)
    entries = sorted(headers.values(), key=lambda info: info.start)
    layout = [item for info in entries for item in float_layout(info.name, info.shape, precision)]
    writer = SafetensorsWriter(target, layout)
    reports = []
    try:
        for info in entries:
            rows, cols = _matrix_shape(info.shape)
            original = bf16_to_f32(read_array(source, info)).reshape(rows, cols)
            if precision == "fp8":
                codes, scales = quantize_fp8(original)
                restored = dequantize_fp8(codes, scales)
                arrays = (codes.reshape(info.shape), scales)
            else:
                codes, scales = quantize_mxfp4(original)
                restored = dequantize_mxfp4(codes, scales, (rows, cols))
                arrays = (codes, scales)
            if not np.isfinite(restored).all():
                raise ValueError(f"Nonfinite reconstructed weight: {info.name}")
            tensor_layout = float_layout(info.name, info.shape, precision)
            for (name, _, _), values in zip(tensor_layout, arrays, strict=True):
                writer.write(name, values)
            error = restored - original
            error_sq = float(np.sum(np.square(error, dtype=np.float64)))
            original_sq = float(np.sum(np.square(original, dtype=np.float64)))
            reports.append({"name": info.name, "shape": list(info.shape), "source_bytes": info.nbytes,
                            "stored_tensors": [name for name, _, _ in tensor_layout],
                            "squared_error": error_sq, "source_squared_norm": original_sq,
                            "max_abs_error": float(np.max(np.abs(error))),
                            "relative_frobenius_error": math.sqrt(error_sq / original_sq) if original_sq else 0.0})
    except BaseException:
        writer._handle.close()
        raise
    digest = writer.close()
    tensor_bytes = sum(math.prod(shape) * {FLOAT8_DTYPE: 1, "U8": 1, "F32": 4}[dtype]
                       for _, dtype, shape in layout)
    return {"file": target.name, "sha256": digest, "bytes": target.stat().st_size,
            "tensor_bytes": tensor_bytes, "tensors": reports, "shared": False}


def target_patterns(entries: list[dict]) -> list[str]:
    """Compact exact HF module selectors, with layer schedule encoded explicitly."""
    tails: dict[str, set[int]] = {}
    for entry in entries:
        match = re.fullmatch(r"model\.layers\.(\d+)\.(.+)\.weight", entry["name"])
        if match is None:
            raise ValueError(f"Unexpected source module name: {entry['name']}")
        tail = re.escape(match[2])
        tail = re.sub(r"(?<=experts)\\\.\d+\\\.", r"\\.\\d+\\.", tail)
        tails.setdefault(tail, set()).add(int(match[1]))
    return [rf"re:^model\.layers\.(?:{'|'.join(map(str, sorted(layers)))})\.{tail}$"
            for tail, layers in sorted(tails.items())]


def _producer() -> dict:
    declared = os.environ.get("PRODUCER_GIT_COMMIT")
    if declared:
        return {"git_commit": declared, "dirty": None,
                "source_snapshot_sha256": os.environ.get("SOURCE_SNAPSHOT_SHA256")}
    try:
        repository = Path(__file__).resolve().parents[3]
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repository,
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=repository, capture_output=True, text=True,
                                    check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = os.environ.get("PRODUCER_GIT_COMMIT"), None
    return {"git_commit": commit, "dirty": dirty,
            "source_snapshot_sha256": os.environ.get("SOURCE_SNAPSHOT_SHA256")}


def export_variant(bank_manifest: Path, output_dir: Path, group_id: str | None, precision: str,
                   workers: int = 1, link_mode: str = "hardlink", verify_bank_hashes: bool = True) -> Path:
    """Export one actual artifact; an explicit validation command follows separately."""
    if workers < 1:
        raise ValueError("workers must be positive")
    spec = variant_spec(group_id, precision)
    bank = load_bank(bank_manifest)
    revision = (bank["source_manifest"].get("source_checkpoint") or {}).get("revision")
    if revision != spec.get("source_revision"):
        raise ValueError(f"Source revision {revision!r} differs from the variant spec {spec.get('source_revision')!r}")
    if verify_bank_hashes:
        verify_bank(bank_manifest)
    checkpoint = Path(bank["source_checkpoint"])
    if output_dir.exists() or output_dir.resolve().is_relative_to(checkpoint.resolve()):
        raise ValueError("Artifact output must be a new directory outside the source checkpoint")
    if file_sha256(checkpoint / "config.json") != bank["source_config_sha256"]:
        raise ValueError("Source config changed after the weight bank was built")
    selected_parts = [part for part in bank["shards"] if group_id is not None and part["group_id"] == group_id]
    if group_id is not None and not selected_parts:
        raise ValueError(f"No weights found for {group_id}")
    output_dir.mkdir(parents=True)
    weights = output_dir / "weights"
    weights.mkdir()
    copy_metadata(checkpoint, weights)
    config = copy.deepcopy(bank["source_config"])
    config.pop("quantization_config", None)
    selected_entries = [entry for part in selected_parts for entry in part["tensors"]]
    if group_id is not None:
        config["quantization_config"] = quantization_config(precision, target_patterns(selected_entries))
    write_json(weights / "config.json", config)
    parts = []
    weight_map = {}
    tensor_bytes = 0
    for part in bank["shards"]:
        if group_id is not None and part["group_id"] == group_id:
            continue
        source = bank_manifest.parent / part["file"]
        if source.stat().st_size != part["bytes"]:
            raise ValueError(f"Weight bank shard changed: {source}")
        link_file(source, weights / part["file"], link_mode)
        parts.append({"file": part["file"], "bytes": part["bytes"], "sha256": part["sha256"],
                      "tensor_bytes": part["tensor_bytes"], "shared": True, "bank_file": part["file"]})
        weight_map.update({entry["name"]: part["file"] for entry in part["tensors"]})
        tensor_bytes += part["tensor_bytes"]
    tasks = [(str(bank_manifest.parent / part["file"]),
              str(weights / part["file"].replace("bank-", f"{precision}-", 1)), precision)
             for part in selected_parts]
    if workers == 1:
        quantized = list(map(_quantize_part, tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            quantized = list(pool.map(_quantize_part, tasks))
    for part in quantized:
        parts.append(part)
        tensor_bytes += part["tensor_bytes"]
        for tensor in part["tensors"]:
            weight_map.update(dict.fromkeys(tensor["stored_tensors"], part["file"]))
    write_json(weights / INDEX_NAME, {"metadata": {"total_size": tensor_bytes}, "weight_map": weight_map})
    inventory_path = output_dir / "inventory.json"
    write_json(inventory_path, {"schema_version": 1, "shards": parts})
    source = bank["source_manifest"]
    origin = copy.deepcopy(source.get("source_checkpoint") or {})
    origin.update({"path": str(checkpoint), "artifact_id": source.get("artifact_id")})
    origin.setdefault("training_tokens_verified", False)
    origin.setdefault("consumed_training_tokens", None)
    fmt = {"bf16": "bf16", "fp8": "fp8_e4m3fn", "fp4": "mxfp4_e2m1"}[precision]
    token = weights / "tokenizer.json"
    requirements = []
    if group_id in {"moe_expert_input", "moe_expert_output"}:
        requirements.append("Independent W13/W2 precision requires a fused-MoE loader/kernel adapter.")
    if group_id == "moe_router":
        requirements.append("The pinned router bypasses quant_config; a router quantization adapter is required.")
    if group_id is not None and group_id.startswith("kda_"):
        requirements.append("KDA quantized loading requires a pinned-model adapter and a runtime check.")
    if group_id == "kda_convolution":
        requirements.append("Convolution weights use a custom row-major [C, product(other dims)] layout; "
                            "standard compressed-tensors Linear loading does not implement this reshape.")
    producer = _producer()
    artifact = {"schema_version": 1, "status": "unverified", "artifact_kind": "hf",
                "artifact_id": f"chonk-{file_sha256(bank_manifest)[:12]}-{spec['variant_id']}-{exporter_sha256()[:8]}",
                "variant_id": spec["variant_id"], "group_id": group_id, "precision": precision,
                "checkpoint": {"path": str(weights.resolve()), "index_sha256": file_sha256(weights / INDEX_NAME),
                               "config_sha256": file_sha256(weights / "config.json"),
                               "shards_manifest_path": str(inventory_path.resolve())},
                "source_checkpoint": origin,
                "tokenizer": {**(source.get("tokenizer") or {}), "path": str(token.resolve()) if token.exists() else None,
                              "sha256": file_sha256(token) if token.exists() else None},
                "quantization": {"format": fmt, "method": "none" if precision == "bf16" else "rtn",
                                 "weight_dtype": {"bf16": "BF16 with unchanged F32 auxiliary tensors",
                                                  "fp8": "float8_e4m3fn", "fp4": "float4_e2m1"}[precision],
                                 "scale_dtype": {"bf16": None, "fp8": "float32", "fp4": "uint8_e8m0"}[precision],
                                 "granularity": {"bf16": "none", "fp8": "block", "fp4": "group"}[precision],
                                 "symmetric": None if precision == "bf16" else True, "zero_point": "none",
                                 "framework": None if precision == "bf16" else "compressed-tensors-compatible serialization",
                                 "framework_version": None,
                                 "serialization_contract_version": None if precision == "bf16" else "0.17.0",
                                 "activation_dtype": None, "requested_activation_dtype": "bfloat16",
                                 "runtime_activation_dtype": None,
                                 "group_id": group_id, "changed_group_count": 0 if group_id is None else 1,
                                 "target_modules": target_patterns(selected_entries),
                                 "excluded_modules": [],
                                 "calibration": {"method": "none", "num_tokens": 0},
                                 "fp8_block_structure": [128, 128] if precision == "fp8" else None,
                                 "group_size": 32 if precision == "fp4" else None},
                "weight_bank": {"manifest_path": str(bank_manifest.resolve()),
                                "manifest_sha256": file_sha256(bank_manifest), "link_mode": link_mode},
                "weights_storage": {"representation_bytes": tensor_bytes,
                                    "inventory_path": str(inventory_path.resolve()),
                                    "new_shard_bytes": sum(part["bytes"] for part in quantized),
                                    "shared_shard_bytes": sum(part["bytes"] for part in parts if part["shared"])},
                "coverage": {"source_tensor_count": bank["tensor_count"],
                             "quantized_tensor_count": len(selected_entries),
                             "copied_tensor_count": bank["tensor_count"] - len(selected_entries)},
                "validation": {"static_check": "not_run", "numerics": "not_run", "generation": "not_run",
                               "tokenized_requests": "not_run", "rolling_loglikelihood": "not_run",
                               "native_eval": "not_run", "report_path": None,
                               "tested_loader_profile_sha256": None},
                "loader_profile_path": None,
                "created_at_utc": datetime.now(UTC).isoformat(), "producer": producer,
                "producer_git_commit": producer["git_commit"],
                "source_snapshot_sha256": os.environ.get("SOURCE_SNAPSHOT_SHA256"),
                "exporter_sha256": exporter_sha256(),
                "loader_compatibility": {"status": "adapter_required" if requirements else "unverified",
                                         "requirements": requirements,
                                         "convolution_layout": "flattened_rows_v1" if group_id == "kda_convolution" else None},
                "variant_spec_sha256": hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest(),
                "notes": "Real low-precision weights, with all other groups byte-identical to the shared bank. "
                         "Export does not establish kernel, activation precision, generation, or evaluation support. "
                         "Keep the shared bank immutable; do not edit hard-linked weights in place."}
    path = output_dir / "artifact.json"
    write_json(path, artifact)
    return path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="Print the 37 committed variant identities")
    for name in ("plan", "bank"):
        sub = commands.add_parser(name)
        sub.add_argument("--source-manifest", type=Path, required=True)
        sub.add_argument("--output-dir", type=Path, required=True)
        if name == "bank":
            sub.add_argument("--workers", type=int, default=1)
    sub = commands.add_parser("export")
    sub.add_argument("--bank-manifest", type=Path, required=True)
    sub.add_argument("--output-dir", type=Path, required=True)
    sub.add_argument("--group", choices=[group.id for group in GROUPS])
    sub.add_argument("--precision", choices=("bf16", "fp8", "fp4"), required=True)
    sub.add_argument("--workers", type=int, default=1)
    sub.add_argument("--link-mode", choices=("hardlink", "symlink"), default="hardlink")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "list":
            print(json.dumps([variant_spec(None, "bf16")] + [variant_spec(group.id, precision)
                             for group in GROUPS for precision in ("fp8", "fp4")], indent=2))
            return 0
        if args.command == "plan":
            inventory = inspect_source(args.source_manifest)
            if args.output_dir.exists() or args.output_dir.resolve().is_relative_to(inventory.checkpoint.resolve()):
                raise ValueError("Plan output must be a new directory outside the source checkpoint")
            args.output_dir.mkdir(parents=True)
            path = args.output_dir / "export-plan.json"
            write_json(path, source_plan(inventory))
        elif args.command == "bank":
            path = build_bank(args.source_manifest, args.output_dir, args.workers)
        else:
            path = export_variant(args.bank_manifest, args.output_dir, args.group, args.precision,
                                  args.workers, args.link_mode)
        print(path)
    except (ValueError, TypeError, KeyError, OSError) as error:
        print(f"Export failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
