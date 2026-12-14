"""Export a data-free RTN W8A16 / W4A16 Chonk checkpoint in compressed-tensors format.

CPU-only and streaming: each source shard is memory-mapped, MLP-scope weights are
quantized one matrix (one expert) at a time, and a new shard is written with a
running SHA256. Every other tensor is copied byte-for-byte. The source checkpoint
is never modified, and the output directory must not exist yet.

Output bundle (``artifact.json`` is written last, so a partial export has none)::

    <output_dir>/
      artifact.json      shared team manifest (status "unverified")
      recipe.yaml        exact recipe that was executed
      inventory.json     per-tensor action, bytes and quantization error; shard hashes
      weights/           HF directory for vLLM: config.json (+quantization_config),
                         tokenizer/remote-code files, index, shards

``--plan-only`` reads safetensors headers only and writes ``export-plan.json``
with the tensor classification and projected storage. Run it first on the real
checkpoint: it is the cheap way to confirm the target scope and tensor layout.

Loading is NOT verified by this script. Whether the pinned vLLM Chonk model maps
``<module>.weight_packed`` for the stacked ``mlp.experts.gate_up_proj`` /
``down_proj`` banks is the D1 compatibility question for Member 3.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml

from .rtn import dequantize, pack_int32, packed_cols, quantize
from .safetensors_io import (
    NUMPY_DTYPES,
    SafetensorsWriter,
    TensorInfo,
    bf16_to_f32,
    file_sha256,
    read_array,
    read_header,
)

INDEX_NAME = "model.safetensors.index.json"
COPY_CHUNK = 64 << 20
FORMATS = {"W8A16": 8, "W4A16": 4}
RUNNABLE_STATUSES = {"unverified", "validated"}
QUANT_SUFFIXES = ("weight_packed", "weight_scale", "weight_shape")
CHANNEL_GROUP_SIZE = -1
REPO_ROOT = Path(__file__).resolve().parents[3]

Layout = list[tuple[str, str, tuple[int, ...]]]


@dataclass(frozen=True)
class Scheme:
    format: str
    bits: int
    group_size: int | None
    targets: tuple[str, ...]
    excluded: tuple[str, ...]

    def selects(self, module: str) -> bool:
        return any(re.search(p, module) for p in self.targets) and not any(
            re.search(p, module) for p in self.excluded
        )


@dataclass(frozen=True)
class TensorPlan:
    info: TensorInfo
    module: str | None  # set when the tensor is quantized

    def layout(self, scheme: Scheme) -> Layout:
        if self.module is None:
            return [(self.info.name, self.info.dtype, self.info.shape)]
        *lead, rows, cols = self.info.shape
        groups = 1 if scheme.group_size is None else cols // scheme.group_size
        return [
            (f"{self.module}.weight_packed", "I32", (*lead, rows, packed_cols(cols, scheme.bits))),
            (f"{self.module}.weight_scale", "BF16", (*lead, rows, groups)),
            (f"{self.module}.weight_shape", "I64", (len(self.info.shape),)),
        ]

    def output_bytes(self, scheme: Scheme) -> int:
        return sum(
            int(np.prod(shape, dtype=np.int64)) * NUMPY_DTYPES[dtype].itemsize
            for _, dtype, shape in self.layout(scheme)
        )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_recipe(path: Path) -> tuple[dict, Scheme]:
    recipe = yaml.safe_load(path.read_text(encoding="utf-8"))
    q = recipe.get("quantization") or {}
    _require(
        recipe.get("status") in RUNNABLE_STATUSES,
        f"{path}: status must be one of {sorted(RUNNABLE_STATUSES)}; draft recipes cannot export",
    )
    artifact_id = recipe.get("artifact_id") or ""
    _require(bool(artifact_id) and "REPLACE" not in artifact_id, f"{path}: set artifact_id")
    _require(q.get("format") in FORMATS, f"{path}: quantization.format must be W8A16 or W4A16")
    bits = FORMATS[q["format"]]
    _require(q.get("method") == "rtn", f"{path}: only data-free method 'rtn' is implemented")
    _require(q.get("weight_dtype") == f"int{bits}", f"{path}: weight_dtype must be int{bits}")
    _require(
        q.get("symmetric") is True and q.get("zero_point") == "none",
        f"{path}: only symmetric quantization without zero-points is implemented",
    )
    _require(q.get("scale_dtype") == "bfloat16", f"{path}: scale_dtype must be bfloat16")
    _require(q.get("activation_dtype") == "bfloat16", f"{path}: activation_dtype must be bfloat16")
    granularity, group_size = q.get("granularity"), q.get("group_size")
    if granularity == "channel":
        _require(group_size is None, f"{path}: channel granularity takes group_size: null")
    else:
        _require(
            granularity == "group" and isinstance(group_size, int) and group_size > 0,
            f"{path}: granularity must be 'channel', or 'group' with a positive group_size",
        )
    targets = tuple(q.get("target_modules") or ())
    _require(bool(targets), f"{path}: target_modules must list at least one regex")
    excluded = tuple(q.get("excluded_modules") or ())
    for pattern in targets + excluded:
        re.compile(pattern)
    return recipe, Scheme(q["format"], bits, group_size, targets, excluded)


def load_source(path: Path, recipe: dict) -> tuple[dict, Path, dict[str, str]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    _require(manifest.get("artifact_kind") == "hf", f"{path}: source must be an HF artifact")
    _require(
        (manifest.get("quantization") or {}).get("method") in {None, "none"},
        f"{path}: source is already quantized",
    )
    checkpoint = Path((manifest.get("checkpoint") or {}).get("path") or "")
    _require(checkpoint.is_dir(), f"{path}: checkpoint.path is not an existing directory")
    expected = recipe.get("source_checkpoint")
    _require(
        expected is None or Path(expected) == checkpoint,
        f"recipe source_checkpoint {expected} differs from manifest path {checkpoint}",
    )
    index = checkpoint / INDEX_NAME
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    else:
        single = checkpoint / "model.safetensors"
        _require(single.is_file(), f"{checkpoint}: no {INDEX_NAME} or model.safetensors")
        weight_map = {name: single.name for name in read_header(single)[0]}
    return manifest, checkpoint, weight_map


def _module_of(info: TensorInfo) -> str | None:
    """Module name for a quantizable weight: 2D ``*.weight`` or a 3D stacked expert bank."""
    if len(info.shape) == 2 and info.name.endswith(".weight"):
        return info.name.removesuffix(".weight")
    if len(info.shape) == 3:  # e.g. model.layers.3.mlp.experts.gate_up_proj [E, out, in]
        return info.name.removesuffix(".weight")
    return None


def plan_shard(path: Path, scheme: Scheme) -> list[TensorPlan]:
    tensors, _ = read_header(path)
    plans = []
    for info in sorted(tensors.values(), key=lambda t: t.start):
        module = _module_of(info)
        in_scope = scheme.selects(module or info.name.removesuffix(".weight"))
        if not in_scope:
            plans.append(TensorPlan(info, None))
            continue
        # Anything in scope must really be quantized; never silently leave it BF16.
        _require(module is not None, f"{info.name}: in target scope but shape {info.shape}")
        _require(info.dtype == "BF16", f"{info.name}: target tensors must be BF16, not {info.dtype}")
        cols = info.shape[-1]
        _require(
            scheme.group_size is None or cols % scheme.group_size == 0,
            f"{info.name}: input dim {cols} not divisible by group size {scheme.group_size}",
        )
        plans.append(TensorPlan(info, module))
    return plans


def _matrices(array: np.ndarray) -> Iterator[np.ndarray]:
    if array.ndim == 2:
        yield array
    else:
        yield from array


def _copy_bytes(source: Path, info: TensorInfo, writer: SafetensorsWriter) -> None:
    with source.open("rb") as handle:
        handle.seek(info.start)
        remaining = info.nbytes
        while remaining:
            block = handle.read(min(COPY_CHUNK, remaining))
            writer.write(info.name, np.frombuffer(block, dtype=np.uint8))
            remaining -= len(block)


def _quantize_tensor(source: Path, plan: TensorPlan, scheme: Scheme, writer: SafetensorsWriter) -> dict:
    module = plan.module
    assert module is not None
    scales, max_ratio, err_sq, ref_sq = [], 0.0, 0.0, 0.0
    for matrix in _matrices(read_array(source, plan.info)):
        weight = bf16_to_f32(matrix)
        codes, scale_bits = quantize(weight, scheme.bits, scheme.group_size)
        writer.write(f"{module}.weight_packed", pack_int32(codes, scheme.bits))
        scales.append(scale_bits)
        error = dequantize(codes, scale_bits) - weight
        step = np.repeat(bf16_to_f32(scale_bits), weight.shape[1] // scale_bits.shape[1], axis=1)
        max_ratio = max(max_ratio, float(np.max(np.abs(error) / step)))
        err_sq += float(np.sum(np.square(error, dtype=np.float64)))
        ref_sq += float(np.sum(np.square(weight, dtype=np.float64)))
    for scale_bits in scales:  # scales follow the packed bank in the layout
        writer.write(f"{module}.weight_scale", scale_bits)
    writer.write(f"{module}.weight_shape", np.asarray(plan.info.shape, dtype="<i8"))
    return {
        "name": plan.info.name,
        "action": "quantize",
        "module": module,
        "shape": list(plan.info.shape),
        "source_bytes": plan.info.nbytes,
        "bytes": plan.output_bytes(scheme),
        "max_error_over_step": max_ratio,
        "relative_frobenius_error": (err_sq / ref_sq) ** 0.5 if ref_sq else 0.0,
    }


def export_shard(source: Path, target: Path, scheme: Scheme) -> dict:
    """Quantize one shard; return its inventory entry (hash, bytes, per-tensor error)."""
    plans = plan_shard(source, scheme)
    writer = SafetensorsWriter(target, [entry for plan in plans for entry in plan.layout(scheme)])
    tensors = []
    try:
        for plan in plans:
            if plan.module is None:
                _copy_bytes(source, plan.info, writer)
                tensors.append({"name": plan.info.name, "action": "copy", "bytes": plan.info.nbytes})
            else:
                tensors.append(_quantize_tensor(source, plan, scheme, writer))
    finally:
        sha256 = writer.close()
    return {"file": target.name, "sha256": sha256, "bytes": target.stat().st_size, "tensors": tensors}


def compressed_tensors_config(scheme: Scheme) -> dict:
    """``config.json`` ``quantization_config`` for compressed-tensors pack-quantized WNA16."""
    weights = {
        "num_bits": scheme.bits,
        "type": "int",
        "symmetric": True,
        "strategy": "channel" if scheme.group_size is None else "group",
        # -1 is compressed-tensors' encoding for per-channel. The pinned vLLM 0.28
        # INT8 MoE path asserts group_size == -1 and rejects null (job 4089027).
        "group_size": CHANNEL_GROUP_SIZE if scheme.group_size is None else scheme.group_size,
        "dynamic": False,
        "actorder": None,
        "observer": "minmax",
        "observer_kwargs": {},
    }
    return {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "config_groups": {
            "group_0": {
                "targets": [f"re:.*{p}.*" for p in scheme.targets],
                "weights": weights,
                "input_activations": None,
                "output_activations": None,
                "format": "pack-quantized",
            }
        },
        "ignore": [f"re:.*{p}.*" for p in scheme.excluded],
        "kv_cache_scheme": None,
        "global_compression_ratio": None,
    }


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _prepare_output(output_dir: Path, checkpoint: Path) -> None:
    _require(not output_dir.exists(), f"{output_dir} already exists; artifacts are immutable")
    _require(
        not output_dir.resolve().is_relative_to(checkpoint.resolve()),
        "output_dir must not be inside the source checkpoint",
    )
    output_dir.mkdir(parents=True)


def plan_export(source_manifest: Path, recipe: Path, output_dir: Path) -> Path:
    """Header-only dry run: classify every tensor and project storage."""
    recipe_data, scheme = load_recipe(recipe)
    _, checkpoint, weight_map = load_source(source_manifest, recipe_data)
    plans = [
        plan for shard in sorted(set(weight_map.values())) for plan in plan_shard(checkpoint / shard, scheme)
    ]
    _prepare_output(output_dir, checkpoint)
    quantized = [p for p in plans if p.module]
    patterns: dict[str, dict] = {}  # layer and expert indices collapsed to N
    for plan in quantized:
        entry = patterns.setdefault(re.sub(r"\.\d+\.", ".N.", plan.info.name), {"count": 0, "shapes": []})
        entry["count"] += 1
        if list(plan.info.shape) not in entry["shapes"]:
            entry["shapes"].append(list(plan.info.shape))
    source_bytes = sum(p.info.nbytes for p in plans)
    output_bytes = sum(p.output_bytes(scheme) for p in plans)
    report = {
        "recipe": str(recipe),
        "source_checkpoint": str(checkpoint),
        "format": scheme.format,
        "group_size": scheme.group_size,
        "quantized_tensor_count": len(quantized),
        "copied_tensor_count": len(plans) - len(quantized),
        "quantized_tensor_patterns": patterns,
        "quantized_source_bytes": sum(p.info.nbytes for p in quantized),
        "source_tensor_bytes": source_bytes,
        "projected_tensor_bytes": output_bytes,
        "projected_ratio": output_bytes / source_bytes if source_bytes else None,
    }
    path = output_dir / "export-plan.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path


def _artifact(
    recipe: dict, scheme: Scheme, source: dict, source_manifest: Path,
    checkpoint: Path, weights: Path, inventory_path: Path, tensor_bytes: int,
) -> dict:
    origin = source.get("source_checkpoint") or {}
    # Cluster runs use a `git archive` copy without .git; the job passes the commit.
    commit = _git("rev-parse", "HEAD")
    if commit:
        source_note = f"git checkout, dirty={bool(_git('status', '--porcelain'))}"
    else:
        commit = os.environ.get("PRODUCER_GIT_COMMIT")
        source_note = "clean git archive of the commit (PRODUCER_GIT_COMMIT)" if commit else "unknown"
    return {
        "schema_version": 1,
        "status": "unverified",
        "artifact_id": recipe["artifact_id"],
        "variant_id": recipe.get("variant_id"),
        "artifact_kind": "hf",
        "checkpoint": {
            "path": str(weights.resolve()),
            "index_sha256": file_sha256(weights / INDEX_NAME),
            "shards_manifest_path": str(inventory_path.resolve()),
        },
        "source_checkpoint": {
            "artifact_id": source.get("artifact_id"),
            "path": str(checkpoint),
            "revision": origin.get("revision"),
            "consumed_training_tokens": origin.get("consumed_training_tokens"),
            "training_tokens_verified": origin.get("training_tokens_verified", False),
            "evidence_path": str(source_manifest.resolve()),
        },
        "tokenizer": source.get("tokenizer"),
        "quantization": {
            "format": scheme.format,
            "method": "rtn",
            "weight_dtype": f"int{scheme.bits}",
            "activation_dtype": recipe["quantization"]["activation_dtype"],
            "granularity": recipe["quantization"]["granularity"],
            "group_size": scheme.group_size,
            "symmetric": True,
            "scale_dtype": "bfloat16",
            "zero_point": "none",
            "target_modules": list(scheme.targets),
            "excluded_modules": list(scheme.excluded),
            "framework": "compressed-tensors pack-quantized layout (repository RTN exporter)",
            "framework_version": None,
            "calibration": {
                "method": "none",
                "dataset_id": None,
                "revision": None,
                "split": None,
                "subset_sha256": None,
                "num_tokens": 0,
                "expert_coverage_path": None,
            },
        },
        "weights_storage": {
            "representation_bytes": tensor_bytes,
            "inventory_path": str(inventory_path.resolve()),
        },
        "loader_profile_path": None,
        "validation": {
            "static_check": "not_run",
            "generation": "not_run",
            "tokenized_requests": "not_run",
            "rolling_loglikelihood": "not_run",
            "native_eval": "not_run",
            "report_path": None,
            "tested_loader_profile_sha256": None,
        },
        "created_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "producer_git_commit": commit,
        "source_snapshot_sha256": None,
        "notes": (
            "RTN data-free export. Loading by the pinned vLLM Chonk model is unverified; "
            f"producer source: {source_note}."
        ),
    }


def export_checkpoint(
    source_manifest: Path, recipe: Path, output_dir: Path, workers: int = 1
) -> Path:
    """Convert a verified source artifact and return the new ``artifact.json`` path."""
    recipe_data, scheme = load_recipe(recipe)
    source, checkpoint, weight_map = load_source(source_manifest, recipe_data)
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    _require("quantization_config" not in config, "source config.json is already quantized")
    shards = sorted(set(weight_map.values()))
    for shard in shards:  # fail on scope/shape problems before writing anything
        plan_shard(checkpoint / shard, scheme)
    _prepare_output(output_dir, checkpoint)
    weights = output_dir / "weights"
    weights.mkdir()

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(export_shard, checkpoint / s, weights / s, scheme) for s in shards]
        inventory = [future.result() for future in futures]

    weight_map_out = {}
    for entry in inventory:
        for tensor in entry["tensors"]:
            names = (
                [tensor["name"]]
                if tensor["action"] == "copy"
                else [f"{tensor['module']}.{suffix}" for suffix in QUANT_SUFFIXES]
            )
            weight_map_out.update(dict.fromkeys(names, entry["file"]))
    tensors = [t for entry in inventory for t in entry["tensors"]]
    tensor_bytes = sum(t["bytes"] for t in tensors)
    index = {"metadata": {"total_size": tensor_bytes}, "weight_map": dict(sorted(weight_map_out.items()))}
    (weights / INDEX_NAME).write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")

    config["quantization_config"] = compressed_tensors_config(scheme)
    (weights / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    for item in checkpoint.iterdir():
        if item.is_file() and item.suffix != ".safetensors" and item.name not in {INDEX_NAME, "config.json"}:
            shutil.copy2(item, weights / item.name)
    shutil.copy2(recipe, output_dir / "recipe.yaml")

    quantized = [t for t in tensors if t["action"] == "quantize"]
    inventory_path = output_dir / "inventory.json"
    inventory_doc = {
        "source_checkpoint": str(checkpoint),
        "format": scheme.format,
        "group_size": scheme.group_size,
        "source_tensor_bytes": sum(t.get("source_bytes", t["bytes"]) for t in tensors),
        "tensor_bytes": tensor_bytes,
        "quantized_tensor_count": len(quantized),
        "worst_max_error_over_step": max((t["max_error_over_step"] for t in quantized), default=None),
        "worst_relative_frobenius_error": max(
            (t["relative_frobenius_error"] for t in quantized), default=None
        ),
        "shards": inventory,
    }
    inventory_path.write_text(json.dumps(inventory_doc, indent=2) + "\n", encoding="utf-8")

    artifact = _artifact(
        recipe_data, scheme, source, source_manifest, checkpoint, weights, inventory_path, tensor_bytes
    )
    path = output_dir / "artifact.json"
    path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    return path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a data-free RTN W8A16/W4A16 checkpoint (compressed-tensors layout)."
    )
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="must not exist yet")
    parser.add_argument("--workers", type=int, default=1, help="shards exported in parallel")
    parser.add_argument("--plan-only", action="store_true", help="read headers only; write export-plan.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.plan_only:
            path = plan_export(args.source_manifest, args.recipe, args.output_dir)
        else:
            path = export_checkpoint(args.source_manifest, args.recipe, args.output_dir, args.workers)
    except (ValueError, FileNotFoundError) as error:
        print(f"export failed: {error}", file=sys.stderr)
        return 2
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
