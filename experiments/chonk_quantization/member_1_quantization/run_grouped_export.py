"""Run Member 1's 37-artifact export and static validation, without submission."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..weight_groups import GROUPS
from .export_grouped import export_variant, exporter_sha256, variant_spec
from .safetensors_io import file_sha256
from .validate_float_checkpoint import validate_float_checkpoint
from .weight_bank import load_bank, verify_bank, write_json


def run_sweep(bank_manifest: Path, output_root: Path, workers: int = 1, samples: int = 16,
              variant_ids: list[str] | None = None, link_mode: str = "hardlink") -> Path:
    bank_manifest = Path(bank_manifest)
    bank_verification = verify_bank(bank_manifest)
    bank = load_bank(bank_manifest)
    if output_root.resolve().is_relative_to(Path(bank["source_checkpoint"]).resolve()):
        raise ValueError("Sweep output must be outside the source checkpoint")
    if workers < 1 or samples < 0:
        raise ValueError("workers must be positive and samples must be nonnegative")
    specs = [(None, "bf16")] + [(group.id, precision) for group in GROUPS for precision in ("fp8", "fp4")]
    valid_ids = {variant_spec(group, precision)["variant_id"] for group, precision in specs}
    if variant_ids is not None and (not variant_ids or not set(variant_ids).issubset(valid_ids)):
        raise ValueError("Unknown or empty variant selection")
    output_root.mkdir(parents=True, exist_ok=True)
    status_path = output_root / "sweep-status.json"
    bank_hash, code_hash = bank_verification["manifest_sha256"], exporter_sha256()
    status: dict
    if status_path.exists():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if (status.get("bank_sha256"), status.get("exporter_sha256")) != (bank_hash, code_hash):
            raise ValueError("Existing sweep belongs to another bank/exporter; choose a new output root")
    else:
        status = {"schema_version": 1, "bank_sha256": bank_hash, "exporter_sha256": code_hash,
                  "configuration_count": 37, "artifacts": {}, "runtime_validation": "not_run"}
    status["bank_verification"] = bank_verification
    status["status"] = "running"
    write_json(status_path, status)
    for group, precision in specs:
        variant_id = variant_spec(group, precision)["variant_id"]
        if variant_ids is not None and variant_id not in variant_ids:
            continue
        previous = status["artifacts"].get(variant_id)
        if previous and previous.get("status") == "static_passed":
            artifact = Path(previous["artifact_manifest"])
            if not artifact.is_file() or file_sha256(artifact) != previous.get("artifact_manifest_sha256"):
                status["status"] = "failed"
                status["artifacts"][variant_id] = {**previous, "status": "failed",
                                                    "error": f"Completed artifact manifest changed: {variant_id}"}
                write_json(status_path, status)
                raise ValueError(f"Completed artifact manifest changed: {variant_id}")
            resume_dir = artifact.parent / "validation-resume-1"
            attempt = 1
            while resume_dir.exists():
                attempt += 1
                resume_dir = artifact.parent / f"validation-resume-{attempt}"
            fresh_report = None
            try:
                fresh_report = validate_float_checkpoint(
                    artifact, resume_dir, samples=samples, verify_shared_hashes=False
                )
                fresh_data = json.loads(fresh_report.read_text(encoding="utf-8"))
                if fresh_data.get("status") != "passed":
                    raise ValueError(f"Static validation failed on resume: {fresh_report}")
            except (OSError, ValueError, KeyError) as error:
                failed = {**previous, "status": "failed", "error": str(error),
                          "output_dir": str(artifact.parent.resolve())}
                if fresh_report is not None and fresh_report.is_file():
                    failed.update({"validation_report": str(fresh_report.resolve()),
                                   "validation_report_sha256": file_sha256(fresh_report)})
                status["status"] = "failed"
                status["artifacts"][variant_id] = failed
                write_json(status_path, status)
                raise
            status["artifacts"][variant_id] = {
                **previous,
                "status": "static_passed",
                "output_dir": str(artifact.parent.resolve()),
                "artifact_manifest": str(artifact.resolve()),
                "artifact_manifest_sha256": file_sha256(artifact),
                "validation_report": str(fresh_report.resolve()),
                "validation_report_sha256": file_sha256(fresh_report),
                "resume_validation_count": int(previous.get("resume_validation_count", 0)) + 1,
                "runtime_validation": "not_run",
            }
            write_json(status_path, status)
            print(json.dumps({"variant_id": variant_id, "status": "revalidated"}), flush=True)
            continue
        directory = output_root / variant_id
        attempt = 1
        while directory.exists():
            attempt += 1
            directory = output_root / f"{variant_id}-attempt-{attempt}"
        status["artifacts"][variant_id] = {"status": "exporting", "output_dir": str(directory.resolve())}
        write_json(status_path, status)
        print(json.dumps({"variant_id": variant_id, "status": "exporting", "output": str(directory)}), flush=True)
        try:
            artifact = export_variant(bank_manifest, directory, group, precision, workers, link_mode,
                                      verify_bank_hashes=False)
            report = validate_float_checkpoint(artifact, directory / "validation", samples=samples)
            data = json.loads(report.read_text(encoding="utf-8"))
            if data["status"] != "passed":
                raise ValueError(f"Static validation failed: {report}")
            status["artifacts"][variant_id] = {
                "status": "static_passed", "artifact_manifest": str(artifact.resolve()),
                "artifact_manifest_sha256": file_sha256(artifact), "validation_report": str(report.resolve()),
                "validation_report_sha256": file_sha256(report), "runtime_validation": "not_run",
                "output_dir": str(artifact.parent.resolve()), "resume_validation_count": 0}
        except (OSError, ValueError, TypeError, KeyError) as error:
            status["status"] = "failed"
            status["artifacts"][variant_id]["status"] = "failed"
            status["artifacts"][variant_id]["error"] = str(error)
            write_json(status_path, status)
            raise
        write_json(status_path, status)
        print(json.dumps({"variant_id": variant_id, "status": "static_passed"}), flush=True)
    completed = sum(entry["status"] == "static_passed" for entry in status["artifacts"].values())
    status["exported_count"] = completed
    status["status"] = "all_exported_static_passed" if completed == 37 else "partial"
    write_json(status_path, status)
    return status_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--variants", nargs="+")
    parser.add_argument("--link-mode", choices=("hardlink", "symlink"), default="hardlink")
    args = parser.parse_args(argv)
    try:
        print(run_sweep(args.bank_manifest, args.output_root, args.workers, args.samples, args.variants, args.link_mode))
    except (ValueError, TypeError, KeyError, OSError) as error:
        print(f"Grouped export stopped: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
