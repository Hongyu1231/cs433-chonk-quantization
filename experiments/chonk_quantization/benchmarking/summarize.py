"""Small, audit-friendly normalizer for vLLM serving benchmark artifacts."""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

import yaml

RAW_FIELDS = {
    "throughput_tokens_per_second": "output_throughput",
    "runtime_seconds": "duration",
    "ttft_p50_ms": "median_ttft_ms",
    "ttft_p95_ms": "p95_ttft_ms",
    "request_latency_p50_ms": "median_e2el_ms",
    "request_latency_p95_ms": "p95_e2el_ms",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def number(value: Any, label: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} is not a real number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be finite and nonnegative")
    return value


def metric(payload: dict[str, Any], key: str, errors: list[str]) -> int | float | None:
    value = payload.get(key)
    if value is None:
        return None
    try:
        return number(value, key)
    except (TypeError, ValueError) as error:
        errors.append(str(error))
        return None


def model_storage(checkpoint: Any) -> dict[str, Any]:
    result: dict[str, Any] = {
        "model_size_gb": None,
        "index_path": None,
        "index_bytes": None,
        "shard_bytes": None,
        "shards": [],
        "error": None,
    }
    if not isinstance(checkpoint, str) or not checkpoint:
        result["error"] = "model_checkpoint is missing"
        return result
    root = Path(checkpoint).expanduser()
    if not root.is_dir():
        result["error"] = "model checkpoint directory is missing or unreadable"
        return result
    root = root.resolve()
    indices = sorted(p for p in root.glob("*.index.json") if p.is_file())
    if len(indices) != 1:
        result["error"] = f"expected one HF index file, found {len(indices)}"
        return result
    index = indices[0].resolve()
    try:
        index.relative_to(root)
        metadata = json.loads(index.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            raise TypeError("HF index must be an object")
        weight_map = metadata.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("HF index has no weight_map")
        names = {name for name in weight_map.values() if isinstance(name, str)}
        if not all(isinstance(name, str) for name in weight_map.values()):
            raise ValueError("HF index contains a non-string shard name")
        shards: list[dict[str, Any]] = []
        total = index.stat().st_size
        for name in sorted(names):
            shard = (root / name).resolve()
            shard.relative_to(root)  # reject traversal and symlinks out of checkpoint
            size = shard.stat().st_size if shard.is_file() else None
            if size is None:
                raise ValueError(f"missing shard: {name}")
            shards.append({"path": str(shard), "bytes": size})
            total += size
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        KeyError,
        TypeError,
        ValueError,
    ) as error:
        result["error"] = str(error)
        return result
    result.update(
        index_path=str(index),
        index_bytes=index.stat().st_size,
        shard_bytes=total - index.stat().st_size,
        shards=shards,
        model_size_gb=total / 1_000_000_000,
    )
    return result


def memory_summary(results: Path) -> dict[str, Any]:
    peaks: dict[str, float] = {}
    sources: list[dict[str, str]] = []
    errors: list[str] = []
    pattern = re.compile(r"gpu-memory-(.+)-(.+)\.log$")
    for path in sorted(results.glob("gpu-memory-*-*.log")):
        match = pattern.fullmatch(path.name)
        if not match:
            continue
        try:
            sources.append({"path": str(path), "sha256": sha256(path)})
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as error:
            errors.append(f"{path}: {error}")
            continue
        for line in text.splitlines():
            try:
                row = next(csv.reader([line.strip()]))
                if len(row) != 6:
                    continue  # ISO marker and unrelated launcher output
                used = float(row[3].strip().replace(",", "").replace("MiB", ""))
                used = float(number(used, "memory.usedMiB"))
            except (TypeError, ValueError, StopIteration):
                continue
            key = f"{match.group(1)}:{row[1].strip()}"
            peaks[key] = max(peaks.get(key, 0.0), used)
    peak = max(peaks.values()) * (1024 * 1024) / 1_000_000_000 if peaks else None
    return {
        "peak_gpu_memory_gb": peak,
        "scope": "shared_run" if peak is not None else None,
        "sample_window": "warmups+all_repetitions" if peak is not None else None,
        "per_gpu_peak_mib": peaks,
        "sources": sources,
        "errors": errors,
    }


def raw_record(
    path: Path, experiment_id: str, model_size: Any, runtime: Any
) -> dict[str, Any]:
    errors: list[str] = []
    artifact: dict[str, Any] = {"path": str(path), "sha256": None}
    try:
        artifact["sha256"] = sha256(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not payload:
            raise ValueError("raw benchmark JSON must be a nonempty object")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        return {
            "experiment_id": experiment_id,
            "repetition": repetition(path, experiment_id),
            "status": "failed",
            **{name: None for name in RAW_FIELDS},
            "loss": None,
            "perplexity": None,
            "peak_gpu_memory_gb": None,
            "model_size_gb": model_size,
            "runtime_versions": runtime,
            "raw_json": artifact,
            "measurement_sources": [str(path)],
            "errors": [str(error)],
        }
    values = {name: metric(payload, key, errors) for name, key in RAW_FIELDS.items()}
    for name in ("throughput_tokens_per_second", "runtime_seconds"):
        if values[name] is None:
            errors.append("required measured metric missing: " + name)
    completed = payload.get("completed")
    expected = payload.get("num_prompts")
    if completed is not None:
        try:
            if number(completed, "completed requests") == 0:
                errors.append("no successful measured requests")
            if expected is not None and completed != number(expected, "num_prompts"):
                errors.append("not all requested prompts completed")
        except (TypeError, ValueError) as error:
            errors.append(str(error))
    return {
        "experiment_id": experiment_id,
        "repetition": repetition(path, experiment_id),
        "status": "failed" if errors else "completed",
        **values,
        "loss": None,
        "perplexity": None,
        "peak_gpu_memory_gb": None,
        "model_size_gb": model_size,
        "runtime_versions": runtime,
        "raw_json": artifact,
        "measurement_sources": [str(path)],
        "errors": errors,
    }


def repetition(path: Path, experiment_id: str) -> int | str | None:
    token = path.stem.removeprefix(f"{experiment_id}-rep-")
    return int(token) if token.isdecimal() else token or None


def summarize(manifest_path: Path, results_dir: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(
        manifest.get("experiment_id"), str
    ):
        raise TypeError("manifest must be an object with experiment_id")
    experiment_id = manifest["experiment_id"]
    runtime: Any = None
    runtime_path = results_dir / "runtime-versions.json"
    top_errors: list[str] = []
    if runtime_path.is_file():
        try:
            runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
            if not isinstance(runtime, dict):
                raise TypeError("runtime-versions.json must be an object")
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as error:
            top_errors.append(f"runtime versions: {error}")
            runtime = None
    storage = model_storage(manifest.get("model_checkpoint"))
    memory = memory_summary(results_dir)
    files = sorted(results_dir.glob(f"{glob.escape(experiment_id)}-rep-*.json"))
    runs = [
        raw_record(path, experiment_id, storage["model_size_gb"], runtime)
        for path in files
    ]
    config: dict[str, Any] = {}
    config_path = Path(manifest.get("config", "__missing_config__"))
    if config_path.is_file():
        if (
            manifest.get("config_sha256")
            and sha256(config_path) != manifest["config_sha256"]
        ):
            top_errors.append("configuration hash differs from executed manifest")
        else:
            parsed = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                config = parsed
    tokenizer = Path(manifest.get("tokenizer", "__missing_tokenizer__"))
    if tokenizer.is_dir():
        tokenizer = tokenizer / "tokenizer.json"
    tokenizer_hash = sha256(tokenizer) if tokenizer.is_file() else None
    for run in runs:
        run.update(
            schema_version=1,
            model_checkpoint=manifest.get("model_checkpoint"),
            quantization_format=manifest.get("quantization_format"),
            quantization_granularity=config.get("quantization_granularity"),
            calibration_method=config.get("calibration_method"),
            node_count=manifest.get("nodes"),
            gpu_count=manifest["nodes"] * manifest["gpus_per_node"]
            if "nodes" in manifest and "gpus_per_node" in manifest
            else None,
            batch_size=config.get("batch_size"),
            sequence_length=config.get("sequence_length"),
            source_git_commit=manifest.get("source_git_commit"),
            source_snapshot_sha256=manifest.get("source_snapshot_sha256"),
            config_sha256=manifest.get("config_sha256"),
            uv_lock_sha256=manifest.get("uv_lock_sha256"),
            container_image_digest=manifest.get("container_image_digest"),
            seed=config.get("seed"),
            tokenizer_sha256=tokenizer_hash,
            consumed_training_tokens=None,
            peak_gpu_memory_scope="reported once in aggregate for shared warmup+measurement window",
        )
    status_path = results_dir / "benchmark-status.json"
    if status_path.is_file():
        executed_status = json.loads(status_path.read_text(encoding="utf-8"))
        if executed_status.get("status") != "completed":
            top_errors.append("benchmark supervisor did not report completion")
        for run in runs:
            run["slurm_job_id"] = executed_status.get("slurm_job_id")
    complete = [run for run in runs if run["status"] == "completed"]

    def median(key: str) -> int | float | None:
        values = [run[key] for run in complete if run.get(key) is not None]
        return statistics.median(values) if values else None

    aggregate = {
        "n_runs": len(runs),
        "n_completed": len(complete),
        "n_failed": len(runs) - len(complete),
        "throughput_tokens_per_second": median("throughput_tokens_per_second"),
        "runtime_seconds": median("runtime_seconds"),
        "median_throughput_tokens_per_second": median("throughput_tokens_per_second"),
        "median_duration_seconds": median("runtime_seconds"),
        "loss": None,
        "perplexity": None,
        "peak_gpu_memory_gb": memory["peak_gpu_memory_gb"],
        "peak_gpu_memory_scope": memory["scope"],
        "model_size_gb": storage["model_size_gb"],
    }
    aggregate.update(
        ttft_p50_median_of_repetitions_ms=median("ttft_p50_ms"),
        request_latency_p50_median_of_repetitions_ms=median("request_latency_p50_ms"),
    )
    if not files:
        top_errors.append("no raw benchmark result files found")
    expected_repetitions = manifest.get("repetitions", 3)
    if len(runs) != expected_repetitions:
        top_errors.append(
            f"expected {expected_repetitions} repetitions, found {len(runs)}"
        )
    top_errors.extend(memory["errors"])
    if storage["error"]:
        top_errors.append(f"model storage: {storage['error']}")
    status = (
        "completed"
        if len(runs) == expected_repetitions
        and not any(run["status"] == "failed" for run in runs)
        else "failed"
    )
    return {
        "schema_version": 1,
        "status": status,
        "experiment_id": experiment_id,
        "postprocessor_sha256": sha256(Path(__file__)),
        "manifest_sha256": sha256(manifest_path),
        "manifest": manifest,
        "runtime_versions": runtime,
        "model_storage": storage,
        "gpu_memory": memory,
        "runs": runs,
        "aggregate": aggregate,
        "errors": top_errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("--manifest", "--results-dir", "--output"):
        parser.add_argument(option, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = summarize(args.manifest, args.results_dir)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as error:
        parser.error(str(error))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
