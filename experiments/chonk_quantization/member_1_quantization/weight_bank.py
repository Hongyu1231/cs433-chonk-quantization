"""Partition the BF16 source once so 37 artifacts can share unchanged shards.

Every shard contains tensors from exactly one experiment group, or only preserved
tensors. An artifact can therefore hard-link all other groups without leaving
duplicate BF16 copies of its quantized tensors in the HF loader's file list.
No weights are read by ``inspect_source``; ``build_bank`` streams raw bytes.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..weight_groups import GROUPS, group_for_tensor
from .export_checkpoint import INDEX_NAME, load_source
from .safetensors_io import SafetensorsWriter, TensorInfo, file_sha256, read_header

BANK_MANIFEST = "bank.json"
PRESERVED = "preserved"
CHUNK = 16 << 20
_VALID_LAYER_TYPES = frozenset({"full_attention", "linear_attention"})
_STACKED_EXPERT_RE = re.compile(
    r"(?:^|\.)mlp\.experts\.(?:gate_up_proj|down_proj)(?:\.weight)?$"
)


def write_json(path: Path, value: dict) -> None:
    # Same-filesystem rename keeps a preemption from truncating sweep state.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
        handle.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
        temporary = Path(handle.name)
    # NamedTemporaryFile creates 0600; manifests must stay readable by the team like the shards.
    temporary.chmod(0o644)
    temporary.replace(path)


@dataclass(frozen=True)
class SourceInventory:
    manifest: dict
    checkpoint: Path
    config: dict
    tensors: list[dict]
    source_manifest_sha256: str
    index_sha256: str | None
    config_sha256: str


def _safe_shard(checkpoint: Path, relative: str) -> Path:
    path = checkpoint / relative
    if Path(relative).is_absolute() or not path.resolve().is_relative_to(checkpoint.resolve()):
        raise ValueError(f"Source shard escapes checkpoint directory: {relative}")
    if not path.is_file():
        raise ValueError(f"Missing source shard: {relative}")
    return path


def inspect_source(source_manifest: Path, require_all_groups: bool = True) -> SourceInventory:
    """Check index/header agreement and classify all weights without payload I/O."""
    manifest, checkpoint, weight_map = load_source(source_manifest, {})
    config_path = checkpoint / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("quantization_config"):
        raise ValueError("Grouped float exports require the unquantized HF source")
    layers = config.get("layer_types")
    if not isinstance(layers, list) or not layers:
        raise ValueError("Source config must contain the explicit layer_types schedule")
    if len(layers) != config.get("num_hidden_layers", len(layers)):
        raise ValueError("layer_types length differs from num_hidden_layers")
    if any(kind not in _VALID_LAYER_TYPES for kind in layers):
        raise ValueError("Unknown layer_types entry; grouped exports support only full_attention and linear_attention")
    tensors = []
    for relative in sorted(set(weight_map.values())):
        path = _safe_shard(checkpoint, relative)
        headers, _ = read_header(path)
        expected = {name for name, shard in weight_map.items() if shard == relative}
        if set(headers) != expected:
            raise ValueError(f"Index/header tensor names disagree: {relative}")
        for info in sorted(headers.values(), key=lambda entry: entry.start):
            if _STACKED_EXPERT_RE.search(info.name):
                raise ValueError(
                    f"Unsupported stacked expert tensor {info.name!r}; use per-expert tensors such as experts.<index>.*"
                )
            group = group_for_tensor(info.name, layers)
            if group is not None and (info.dtype != "BF16" or len(info.shape) not in {2, 3}):
                raise ValueError(f"{info.name}: selected weights must be 2D/3D BF16, got {info.dtype} {info.shape}")
            if not all(dim > 0 for dim in info.shape):
                raise ValueError(f"{info.name}: empty tensors are not supported")
            tensors.append({"name": info.name, "dtype": info.dtype, "shape": list(info.shape),
                            "source_file": relative, "start": info.start, "end": info.end,
                            "bytes": info.nbytes, "group_id": group})
    found = {entry["group_id"] for entry in tensors}
    missing = {group.id for group in GROUPS} - found
    if require_all_groups and missing:
        raise ValueError(f"Source is missing required weight groups: {sorted(missing)}")
    index = checkpoint / INDEX_NAME
    return SourceInventory(manifest, checkpoint, config, tensors, file_sha256(source_manifest),
                           file_sha256(index) if index.exists() else None, file_sha256(config_path))


def _float_bytes(shape: list[int], precision: str) -> int:
    rows, cols = shape[0], int(np.prod(shape[1:], dtype=np.int64))
    if precision == "fp8":
        return rows * cols + 4 * ((rows + 127) // 128) * ((cols + 127) // 128)
    return rows * ((cols + 1) // 2) + rows * ((cols + 31) // 32)


def source_plan(inventory: SourceInventory) -> dict:
    groups: list[dict] = []
    for group in GROUPS:
        entries = [entry for entry in inventory.tensors if entry["group_id"] == group.id]
        groups.append({"group_id": group.id, "family": group.family,
                       "tensor_count": len(entries), "source_tensor_bytes": sum(e["bytes"] for e in entries),
                       "fp8_tensor_bytes": sum(_float_bytes(e["shape"], "fp8") for e in entries),
                       "fp4_tensor_bytes": sum(_float_bytes(e["shape"], "fp4") for e in entries),
                       "shapes": sorted({tuple(e["shape"]) for e in entries})})
    bank_bytes = sum(entry["bytes"] for entry in inventory.tensors)
    added = sum(group["fp8_tensor_bytes"] + group["fp4_tensor_bytes"] for group in groups)
    return {"schema_version": 1, "operation": "header_only_plan", "source_checkpoint": str(inventory.checkpoint),
            "source_index_sha256": inventory.index_sha256, "source_config_sha256": inventory.config_sha256,
            "source_tensor_count": len(inventory.tensors), "weight_group_count": len(groups),
            "configuration_count": 1 + 2 * len(groups), "groups": groups,
            "shared_bank_tensor_bytes": bank_bytes, "additional_quantized_tensor_bytes": added,
            "projected_unique_tensor_bytes": bank_bytes + added,
            "storage_note": "Excludes headers and text metadata; requires hard links on one filesystem.",
            "runtime_validation": "not_run"}


def _copy_part(args: tuple[str, str, list[dict]]) -> dict:
    source, destination, entries = args
    writer = SafetensorsWriter(Path(destination), [(e["name"], e["dtype"], tuple(e["shape"])) for e in entries])
    try:
        with Path(source).open("rb") as handle:
            for entry in entries:
                handle.seek(entry["start"])
                remaining = entry["bytes"]
                while remaining:
                    block = handle.read(min(CHUNK, remaining))
                    if not block:
                        raise ValueError(f"Short read of {entry['name']}")
                    writer.write(entry["name"], np.frombuffer(block, dtype=np.uint8))
                    remaining -= len(block)
    except BaseException:
        writer._handle.close()
        raise
    digest = writer.close()
    return {"file": Path(destination).name, "group_id": entries[0]["group_id"],
            "sha256": digest, "bytes": Path(destination).stat().st_size,
            "tensor_bytes": sum(e["bytes"] for e in entries), "tensors": entries}


def build_bank(source_manifest: Path, output_dir: Path, workers: int = 1) -> Path:
    """Write an immutable shared weight bank; never modify or link the source."""
    if workers < 1:
        raise ValueError("workers must be positive")
    inventory = inspect_source(source_manifest)
    if output_dir.exists() or output_dir.resolve().is_relative_to(inventory.checkpoint.resolve()):
        raise ValueError("Bank output must be a new directory outside the source checkpoint")
    output_dir.mkdir(parents=True)
    write_json(output_dir / "export-plan.json", source_plan(inventory))
    tasks = []
    for ordinal, relative in enumerate(sorted({e["source_file"] for e in inventory.tensors}), start=1):
        entries = [entry for entry in inventory.tensors if entry["source_file"] == relative]
        for group in sorted({entry["group_id"] or PRESERVED for entry in entries}):
            selected = [e for e in entries if (e["group_id"] or PRESERVED) == group]
            target = output_dir / f"bank-{group}-{ordinal:05d}.safetensors"
            tasks.append((str(inventory.checkpoint / relative), str(target), selected))
    if workers == 1:
        parts = list(map(_copy_part, tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(_copy_part, tasks))
    data = {"schema_version": 1, "status": "complete", "source_manifest": inventory.manifest,
            "source_manifest_sha256": inventory.source_manifest_sha256,
            "source_checkpoint": str(inventory.checkpoint.resolve()),
            "source_index_sha256": inventory.index_sha256, "source_config_sha256": inventory.config_sha256,
            "source_config": inventory.config, "groups": [group.id for group in GROUPS], "shards": parts,
            "tensor_count": len(inventory.tensors), "tensor_bytes": sum(e["bytes"] for e in inventory.tensors)}
    path = output_dir / BANK_MANIFEST
    write_json(path, data)
    return path


def load_bank(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("status") != "complete" or data.get("schema_version") != 1:
        raise ValueError("Weight bank is incomplete or has an unknown schema")
    if data.get("groups") != [group.id for group in GROUPS]:
        raise ValueError("Weight bank group definitions differ from this exporter")
    bank_root = path.resolve().parent
    source_value = data.get("source_checkpoint")
    if not isinstance(source_value, str) or not source_value:
        raise ValueError("Weight bank has no declared source checkpoint")
    source_root = Path(source_value).resolve()
    if not source_root.is_dir():
        raise ValueError(f"Weight bank source checkpoint is not a directory: {source_value}")
    parts = data.get("shards")
    if not isinstance(parts, list) or not parts:
        raise ValueError("Weight bank has no shard list")
    seen_files: set[str] = set()
    seen_tensors: set[str] = set()
    checked_source_files: set[str] = set()
    for part in parts:
        if not isinstance(part, dict):
            raise TypeError("Weight bank shard entry must be an object")
        relative = part.get("file")
        if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
            raise ValueError(f"Unsafe weight bank shard path: {relative!r}")
        # Bank shards are generated directly below bank_root.  Reject both path
        # separators so a manifest cannot redirect export/link operations.
        if Path(relative).name != relative or "/" in relative or "\\" in relative:
            raise ValueError(f"Weight bank shard path must be a relative basename: {relative!r}")
        shard = (bank_root / relative).resolve()
        if not shard.is_relative_to(bank_root) or not shard.is_file():
            raise ValueError(f"Weight bank shard escapes or is missing: {relative!r}")
        if relative in seen_files:
            raise ValueError(f"Duplicate weight bank shard: {relative}")
        seen_files.add(relative)
        tensors = part.get("tensors")
        if not isinstance(tensors, list) or not tensors:
            raise ValueError(f"Weight bank shard has no tensor inventory: {relative}")
        for entry in tensors:
            if not isinstance(entry, dict):
                raise TypeError(f"Invalid tensor inventory in bank shard: {relative}")
            name = entry.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError(f"Invalid tensor name in bank shard: {relative}")
            if name in seen_tensors:
                raise ValueError(f"Duplicate tensor in weight bank: {name}")
            seen_tensors.add(name)
            if _STACKED_EXPERT_RE.search(name):
                raise ValueError(
                    f"Unsupported stacked expert tensor {name!r}; use per-expert tensors such as experts.<index>.*"
                )
            source_file = entry.get("source_file")
            if not isinstance(source_file, str) or not source_file or Path(source_file).is_absolute():
                raise ValueError(f"Unsafe source shard path in bank inventory: {source_file!r}")
            if source_file not in checked_source_files:
                source_path = (source_root / source_file).resolve()
                if not source_path.is_relative_to(source_root) or not source_path.is_file():
                    raise ValueError(f"Source shard escapes or is missing: {source_file!r}")
                checked_source_files.add(source_file)
    return data


def verify_bank(bank_manifest: Path) -> dict:
    """Verify every immutable bank shard and return one reusable check record.

    The sweep calls this once before exporting any variant.  Per-artifact
    validation can then avoid hashing the same shared shards 37 times while the
    sweep status still records exactly which bank manifest and shard set were
    checked.
    """

    bank_manifest = Path(bank_manifest)
    data = load_bank(bank_manifest)
    checked_bytes = 0
    bank_root = bank_manifest.resolve().parent
    for part in data["shards"]:
        path = bank_root / part["file"]
        expected_bytes = part.get("bytes")
        if not isinstance(expected_bytes, int) or expected_bytes < 0:
            raise ValueError(f"Invalid byte count for weight bank shard: {part['file']}")
        actual_bytes = path.stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"Weight bank shard size mismatch: {part['file']} ({actual_bytes} != {expected_bytes})"
            )
        expected_hash = part.get("sha256")
        actual_hash = file_sha256(path)
        if actual_hash != expected_hash:
            raise ValueError(f"Weight bank shard hash mismatch: {part['file']}")
        checked_bytes += actual_bytes
    return {
        "status": "passed",
        "manifest_sha256": file_sha256(bank_manifest),
        "checked_shards": len(data["shards"]),
        "check_count": len(data["shards"]),
        "checked_bytes": checked_bytes,
    }


def link_file(source: Path, destination: Path, mode: str = "hardlink") -> None:
    """Hard links fail rather than silently copying hundreds of GB across volumes."""
    if mode == "hardlink":
        os.link(source, destination)
    elif mode == "symlink":
        destination.symlink_to(source.resolve())
    else:
        raise ValueError("link mode must be hardlink or symlink")


def copy_metadata(checkpoint: Path, weights: Path) -> None:
    allowed = {".json", ".py", ".model", ".txt", ".tiktoken", ".jinja", ".yaml"}
    for path in checkpoint.iterdir():
        if path.is_file() and path.suffix in allowed and path.name not in {"config.json", INDEX_NAME}:
            shutil.copyfile(path, weights / path.name)


def tensor_info(entry: dict) -> TensorInfo:
    return TensorInfo(entry["name"], entry["dtype"], tuple(entry["shape"]), entry["start"], entry["end"])
