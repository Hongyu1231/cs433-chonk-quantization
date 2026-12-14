"""Shared identities and artifact checks for the grouped experiment."""

from __future__ import annotations

from pathlib import Path

from ..weight_groups import GROUPS
from .quality_data import read_config, sha256

BASELINE = "baseline-bf16"
VARIANTS = (BASELINE,) + tuple(f"{group.id}-{precision}" for group in GROUPS for precision in ("fp8", "fp4"))
INDEX = "model.safetensors.index.json"


def verify_artifact(path: Path, expected_variant: str) -> dict:
    if expected_variant not in VARIANTS:
        raise ValueError(f"Unknown grouped variant {expected_variant}")
    artifact = read_config(path)
    group, precision = (None, "bf16") if expected_variant == BASELINE else expected_variant.rsplit("-", 1)
    if (artifact["variant_id"], artifact["group_id"], artifact["precision"]) != (expected_variant, group, precision):
        raise ValueError("Artifact variant, group, or precision mismatch")
    quantization = artifact["quantization"]
    expected_format = {"bf16": "bf16", "fp8": "fp8_e4m3fn", "fp4": "mxfp4_e2m1"}[precision]
    if (quantization["format"], quantization["group_id"], quantization["changed_group_count"]) != (
        expected_format, group, int(group is not None)
    ):
        raise ValueError("Unexpected grouped quantization contract")
    calibration = quantization["calibration"]
    if (calibration["method"], calibration["num_tokens"]) != ("none", 0):
        raise ValueError("The protocol requires calibration-free artifacts")
    weights = path.parent / "weights"
    if weights.resolve() != Path(artifact["checkpoint"]["path"]).resolve():
        raise ValueError("Manifest checkpoint path differs from the artifact weights directory")
    for name, expected in (
        (INDEX, artifact["checkpoint"]["index_sha256"]),
        ("config.json", artifact["checkpoint"]["config_sha256"]),
        ("tokenizer.json", artifact["tokenizer"]["sha256"]),
    ):
        if sha256(weights / name) != expected:
            raise ValueError(f"Artifact hash mismatch for {name}")
    return artifact


def identity(artifact: dict) -> dict:
    return {
        "artifact_id": artifact["artifact_id"],
        "variant_id": artifact["variant_id"],
        "group_id": artifact["group_id"],
        "precision": artifact["precision"],
        "quantization_format": artifact["quantization"]["format"],
        "weight_bank_sha256": artifact["weight_bank"]["manifest_sha256"],
        "source_checkpoint": artifact["source_checkpoint"],
        "checkpoint_index_sha256": artifact["checkpoint"]["index_sha256"],
        "checkpoint_config_sha256": artifact["checkpoint"]["config_sha256"],
    }
