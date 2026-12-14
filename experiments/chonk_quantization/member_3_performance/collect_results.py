"""Join grouped size, quality, and verified performance evidence by artifact ID."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import subprocess
import tarfile
from pathlib import Path, PurePosixPath

from .pilot import BASELINE, NATIVE_PROFILES, sha256, smoke_evidence, verify_native_log
from .size_table import EXPORT, SMOKE

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parents[1]
QUALITY_REF = "49c50b4f2e5d024aafbc232510259c464c64f730"
QUALITY_PATH = (
    "experiments/chonk_quantization/report/data/chonk-wikitext2-quality-20261208.json"
)
PILOT = PROJECT / "report/data/grouped-performance-pilot-4131827.json"
SWEEP = PROJECT / "report/data/grouped-sweep-20261209.json"
METRICS = {
    "output_tokens_per_second": "output_throughput",
    "ttft_p50_ms": "median_ttft_ms",
    "ttft_p95_ms": "p95_ttft_ms",
    "ttft_p99_ms": "p99_ttft_ms",
    "itl_p50_ms": "median_itl_ms",
    "itl_p95_ms": "p95_itl_ms",
    "itl_p99_ms": "p99_itl_ms",
    "e2e_p50_ms": "median_e2el_ms",
    "e2e_p95_ms": "p95_e2el_ms",
    "e2e_p99_ms": "p99_e2el_ms",
    "measured_seconds": "duration",
}
MATCH_FIELDS = (
    "source_git_commit",
    "source_checkpoint",
    "container_image_digest",
    "tokenizer_sha256",
    "nodes",
    "gpus_per_node",
    "gpu_names",
    "config_sha256",
    "runtime_help_sha256",
)
WORKLOAD_FIELDS = (
    "input_length",
    "output_length",
    "num_prompts",
    "num_warmups",
    "max_concurrency",
    "repetitions",
    "seed",
    "endpoint",
)


def index_by_artifact(rows):
    indexed = {row["artifact_id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("duplicate artifact ID")
    return indexed


def verify_archive(path):
    """Read only named members and verify hashes without unpacking the archive."""
    with tarfile.open(path, "r:gz") as archive:
        files = {}
        for member in archive:
            if member.isfile():
                if member.name in files:
                    raise ValueError(f"duplicate archive member: {member.name}")
                files[member.name] = member

        def read(name):
            with archive.extractfile(files[name]) as handle:
                return handle.read()

        statuses = [
            name for name in files if PurePosixPath(name).name == "pair-status.json"
        ]
        if len(statuses) != 1:
            raise ValueError(f"expected one completed pair-status.json in {path.name}")
        root = PurePosixPath(statuses[0]).parent
        status = json.loads(read(statuses[0]))
        if status["status"] != "completed":
            raise ValueError(f"benchmark did not complete: {path.name}")

        rows = []
        expected_match = None
        for artifact in status["artifacts"]:
            variant = artifact["variant_id"]
            prefix = root / variant
            summary_name = str(prefix / "summary.json")
            summary_payload = read(summary_name)
            summary = json.loads(summary_payload)
            manifest_payload = read(str(prefix / "benchmark-manifest.json"))
            manifest = json.loads(manifest_payload)
            plan = json.loads(read(str(prefix / "benchmark-plan.json")))
            completion = json.loads(read(str(prefix / "benchmark-status.json")))
            if (
                summary["status"] != "completed"
                or summary["errors"]
                or completion["status"] != "completed"
                or hashlib.sha256(manifest_payload).hexdigest()
                != summary["manifest_sha256"]
                or manifest != summary["manifest"]
                or manifest["artifact_id"] != artifact["artifact_id"]
                or completion["slurm_job_id"] != str(root.name)
                or completion["runtime_path"] != "native"
                or manifest["dequantize_on_load"]
            ):
                raise ValueError(f"invalid manifest or completion record: {prefix}")
            comparison = (
                [manifest[key] for key in MATCH_FIELDS],
                [plan[key] for key in WORKLOAD_FIELDS],
                manifest["server_command"][3:],
                manifest.get("native_profile"),
                manifest.get("native_shim_sha256"),
            )
            if expected_match is not None and comparison != expected_match:
                raise ValueError(
                    f"serving settings or workload differ within job: {prefix}"
                )
            expected_match = comparison

            repetitions = []
            for record in summary["runs"]:
                raw_ref = record["raw_json"]
                filename = PurePosixPath(raw_ref["path"]).name
                payload = read(str(prefix / filename))
                raw = json.loads(payload)
                if (
                    hashlib.sha256(payload).hexdigest() != raw_ref["sha256"]
                    or raw["completed"] != plan["num_prompts"]
                    or raw["total_output_tokens"]
                    != plan["num_prompts"] * plan["output_length"]
                ):
                    raise ValueError(f"invalid repetition evidence: {filename}")
                metrics = {key: raw[field] for key, field in METRICS.items()}
                if any(
                    not math.isfinite(value) or value < 0 for value in metrics.values()
                ):
                    raise ValueError(f"invalid measured value: {filename}")
                repetitions.append(
                    {
                        "repetition": record["repetition"],
                        **metrics,
                        "raw_file": filename,
                        "raw_sha256": raw_ref["sha256"],
                        "completed_requests": raw["completed"],
                        "output_tokens": raw["total_output_tokens"],
                    }
                )
            if sorted(item["repetition"] for item in repetitions) != list(
                range(1, plan["repetitions"] + 1)
            ):
                raise ValueError(f"missing or repeated benchmark repetitions: {prefix}")

            memory = summary["gpu_memory"]
            for source in memory["sources"]:
                name = PurePosixPath(source["path"]).name
                if (
                    hashlib.sha256(read(str(prefix / name))).hexdigest()
                    != source["sha256"]
                ):
                    raise ValueError(f"GPU sample hash differs: {name}")
            if (
                not memory["sources"]
                or len(memory["per_gpu_peak_mib"]) != manifest["gpus_per_node"]
            ):
                raise ValueError(f"incomplete GPU sample provenance: {prefix}")
            server_log = read(str(prefix / "server.log"))
            uses_shim = manifest["fp8_shim_enabled"]
            profile = manifest.get("native_profile")
            if profile and (
                profile not in NATIVE_PROFILES or not manifest.get("native_shim_sha256")
            ):
                raise ValueError(f"invalid native loader profile: {prefix}")
            verify_native_log(
                server_log.decode(errors="replace"), variant, uses_shim, profile
            )
            dp0_load = re.search(
                rb"\(Worker_DP0_EP0 pid=\d+\).*Model loading took ([\d.]+) GiB memory and ([\d.]+) seconds",
                server_log,
            )
            row = {
                key: statistics.median(item[key] for item in repetitions)
                for key in METRICS
            }
            rows.append(
                {
                    "variant_id": variant,
                    "artifact_id": artifact["artifact_id"],
                    "runtime_path": completion["runtime_path"],
                    "fp8_shim": uses_shim,
                    **(
                        {
                            "native_profile": profile,
                            "native_shim_sha256": manifest["native_shim_sha256"],
                        }
                        if profile
                        else {}
                    ),
                    "mxfp4_linear_kernels": sorted(
                        {
                            name.decode("ascii")
                            for name in re.findall(
                                rb"Using ([A-Za-z0-9_]+) for MXFP4 GEMM", server_log
                            )
                        }
                    ),
                    "source_git_commit": manifest["source_git_commit"],
                    "container_image_digest": manifest["container_image_digest"],
                    "checkpoint_manifest_sha256": artifact["artifact_manifest_sha256"],
                    "summary_sha256": hashlib.sha256(summary_payload).hexdigest(),
                    "server_log_sha256": hashlib.sha256(server_log).hexdigest(),
                    "n_repetitions": len(repetitions),
                    "repetitions": repetitions,
                    "startup_to_ready_seconds": completion["startup_to_ready_seconds"],
                    "vllm_dp0_load_seconds": float(dp0_load[2]) if dp0_load else None,
                    "vllm_dp0_load_memory_gib": float(dp0_load[1])
                    if dp0_load
                    else None,
                    "peak_gpu_memory_gb": memory["peak_gpu_memory_gb"],
                    "per_gpu_peak_mib": memory["per_gpu_peak_mib"],
                    **row,
                }
            )
    return {
        "job_id": str(root.name),
        "archive_status": "verified",
        "archive_sha256": sha256(path),
        "archive_file": path.name,
        "variants": rows,
    }


def collect(archives):
    export = json.loads(EXPORT.read_bytes())
    smoke = {
        row["variant_id"]: row for row in json.loads(SMOKE.read_bytes())["variants"]
    }
    quality_payload = subprocess.check_output(
        ["git", "show", f"{QUALITY_REF}:{QUALITY_PATH}"], cwd=REPO
    )
    quality = json.loads(quality_payload)
    sizes = index_by_artifact(export["variants"])
    exports = {row["variant_id"]: row for row in sizes.values()}
    native = smoke_evidence(exports)
    for profile in NATIVE_PROFILES:
        for variant, record in smoke_evidence(
            exports, profile, require_current_shim=False
        ).items():
            if variant != BASELINE:
                native[variant] = record
    scores = index_by_artifact(quality["variants"])
    if not quality["complete"] or len(sizes) != 37 or sizes.keys() != scores.keys():
        raise ValueError(
            "quality and export artifact identities must match all 37 configurations"
        )
    baseline_size = next(
        row["representation_bytes"]
        for row in sizes.values()
        if row["variant_id"] == BASELINE
    )
    jobs = {}
    for path in archives:
        job = verify_archive(path)
        if job["job_id"] in jobs:
            raise ValueError(f"duplicate Slurm job archive: {job['job_id']}")
        jobs[job["job_id"]] = job
    pilot = json.loads(PILOT.read_bytes())
    if pilot["job_id"] in jobs:
        jobs[pilot["job_id"]].update(
            state=pilot["state"],
            elapsed_seconds=pilot["elapsed_seconds"],
            accounting_source="Clariden sacct output",
        )
    else:
        jobs[pilot["job_id"]] = pilot
    sweep = json.loads(SWEEP.read_bytes())["performance_submission"]
    for record in (
        sweep["mx_fp4_validation"],
        *sweep["remaining_native_batches"].get("tasks", []),
        *sweep.get("normal_recovery", {}).get("tasks", []),
        *sweep.get("extended_native_batches", []),
    ):
        job_id = record["job_id"]
        if job_id in jobs and "elapsed_seconds" in record:
            jobs[job_id].update(
                state=record["state"],
                elapsed_seconds=record["elapsed_seconds"],
                accounting_source="Clariden sacct output",
            )
            if "exit_code" in record:
                jobs[job_id]["exit_code"] = record["exit_code"]
    performance = {artifact_id: [] for artifact_id in sizes}
    for job in jobs.values():
        baseline, *candidates = job["variants"]
        if baseline["variant_id"] != BASELINE or not candidates:
            raise ValueError(f"job {job['job_id']} has no matched BF16 comparison")
        for run in job["variants"]:
            artifact_id = run["artifact_id"]
            export_row = sizes[artifact_id]
            if run["variant_id"] != export_row["variant_id"] or (
                job["archive_status"] == "verified"
                and run["checkpoint_manifest_sha256"]
                != export_row["artifact_manifest_sha256"]
            ):
                raise ValueError(f"performance identity mismatch: {artifact_id}")
            performance[artifact_id].append(
                {
                    "job_id": job["job_id"],
                    "archive_status": job["archive_status"],
                    "output_change_pct": 100
                    * (
                        run["output_tokens_per_second"]
                        / baseline["output_tokens_per_second"]
                        - 1
                    ),
                    "peak_gpu_memory_saved_pct": 100
                    * (1 - run["peak_gpu_memory_gb"] / baseline["peak_gpu_memory_gb"]),
                    **run,
                }
            )

    rows = []
    for artifact_id, size in sizes.items():
        variant = size["variant_id"]
        score = scores[artifact_id]
        path = smoke[variant]["runtime_path"]
        if (
            score["variant_id"] != variant
            or score["quantization_format"] != size["format"]
            or score["status"] != "completed"
            or score["loader_mode"] != path
        ):
            raise ValueError(f"quality metadata mismatch: {artifact_id}")
        rows.append(
            {
                "artifact_id": artifact_id,
                "variant_id": variant,
                "format": size["format"],
                "logical_weight_bytes": size["representation_bytes"],
                "weight_saved_bytes": baseline_size - size["representation_bytes"],
                "quality_loader_path": path,
                "quality_scored_tokens": score["scored_tokens"],
                "mean_nll": score["loss"],
                "delta_nll": score["delta_nll"],
                "perplexity": score["perplexity"],
                "native_performance_status": "measured"
                if performance[artifact_id]
                else "awaiting_benchmark"
                if native[variant]["runtime_path"] == "native"
                else "requires_compatible_loader",
                "performance": performance[artifact_id],
            }
        )
    return {
        "schema_version": 1,
        "export_job": export["job"],
        "quality_git_commit": QUALITY_REF,
        "quality_source_sha256": hashlib.sha256(quality_payload).hexdigest(),
        "quality_dataset_revision": quality["dataset"]["revision"],
        "performance_jobs": {
            id_: {k: v for k, v in job.items() if k != "variants"}
            for id_, job in jobs.items()
        },
        "variants": rows,
    }


def render_comparison(data):
    lines = [
        "# Grouped Chonk model comparison",
        "",
        "Throughput change and peak GPU memory savings use the BF16 control from the same Slurm job.",
        "The BF16 row shows the first verified control. The JSON retains all controls",
        "and all raw repetition hashes. Quality metrics use the same 264,526",
        "WikiText-2 validation tokens for every variant.",
        "[Full results and artifact IDs](grouped-member3-results.json)",
        "",
        "| Variant | Weight GB | Mean NLL | Δ NLL | Perplexity | Quality loader | Performance loader | Output tok/s | Throughput change | GPU peak GB | GPU memory saved | Job |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in data["variants"]:
        matches = [
            run for run in row["performance"] if run["archive_status"] == "verified"
        ]
        if matches:
            run = matches[0]
            performance_loader = run.get("native_profile", "Native")
            performance = (
                f"{performance_loader} | {run['output_tokens_per_second']:.2f} | "
                f"{run['output_change_pct']:+.2f}% | {run['peak_gpu_memory_gb']:.2f} | "
                f"{run['peak_gpu_memory_saved_pct']:.2f}% | `{run['job_id']}`"
            )
        else:
            status = {
                "requires_compatible_loader": "Requires native loader",
                "awaiting_benchmark": "Awaiting benchmark",
                "measured": "Raw archive pending",
            }[row["native_performance_status"]]
            performance = f"— | — | — | — | — | {status}"
        loader = "Native" if row["quality_loader_path"] == "native" else "BF16 on load"
        lines.append(
            f"| `{row['variant_id']}` | {row['logical_weight_bytes'] / 1e9:.9f} | "
            f"{row['mean_nll']:.6f} | {row['delta_nll']:+.6f} | {row['perplexity']:.6f} | "
            f"{loader} | {performance} |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, action="append", default=[])
    parser.add_argument(
        "--markdown", action="store_true", help="render the comparison table"
    )
    args = parser.parse_args()
    data = collect(args.archive)
    print(render_comparison(data) if args.markdown else json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
