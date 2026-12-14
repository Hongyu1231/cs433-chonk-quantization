"""Verify a Clariden grouped smoke archive and emit pilot eligibility evidence."""

import argparse
import hashlib
import json
import math
import re
import tarfile
from pathlib import Path, PurePosixPath

from .pilot import (
    BASELINE,
    FP8_MARKER,
    NATIVE_PROFILES,
    RUNTIME,
    native_shim_hashes,
    sha256,
    verify_native_log,
    write_json,
)
from .size_table import EXPORT


def verify_smoke(path, job, commit, variants, profile):
    exports = {
        row["variant_id"]: row for row in json.loads(EXPORT.read_bytes())["variants"]
    }
    with tarfile.open(path, "r:gz") as archive:
        members = {}
        for member in archive:
            if member.isfile():
                if member.name in members:
                    raise ValueError(f"duplicate archive member: {member.name}")
                members[member.name] = member

        def read(name):
            with archive.extractfile(members[f"{job}/{name}"]) as handle:
                return handle.read()

        versions = json.loads(read("versions.json"))
        if any(versions.get(name) != version for name, version in RUNTIME.items()):
            raise ValueError(f"unexpected runtime versions: {versions}")
        if not versions.get("torch", "").startswith("2.13.0a0"):
            raise ValueError(f"unexpected PyTorch version: {versions.get('torch')}")
        rows = []
        for variant in variants:
            published = exports[variant]
            model_dir = PurePosixPath(published["artifact_manifest"]).parent / "weights"
            if read(f"{variant}/status").strip() != b"passed" or read(
                f"{variant}/model_dir"
            ).decode().strip() != str(model_dir):
                raise ValueError(
                    f"{variant}: no passing run from the published weights"
                )
            payload = read(f"{variant}/smoke.json")
            smoke = json.loads(payload)
            generations = smoke["generations"]
            if len(generations) != 4 or any(
                not row["text"].strip() or row["completion_tokens"] < 1
                for row in generations
            ):
                raise ValueError(f"{variant}: expected four nonempty completions")
            likelihood = smoke["likelihood"]
            if len(likelihood) != 5 or any(
                not math.isfinite(row["mean_nll"]) for row in likelihood.values()
            ):
                raise ValueError(
                    f"{variant}: missing or invalid prompt likelihood checks"
                )
            log = read(f"{variant}/server.log")
            decoded = log.decode(errors="replace")
            shim = FP8_MARKER in decoded
            verify_native_log(decoded, variant, shim, profile)
            kernels = sorted(set(re.findall(r"Using (\w+) for MXFP4 GEMM", decoded)))
            if (
                published["format"] == "mxfp4_e2m1"
                and profile not in ("kda_convolution", "moe_experts")
                and not kernels
            ):
                raise ValueError(f"{variant}: no MXFP4 kernel selection in server log")
            rows.append(
                {
                    "variant_id": variant,
                    "artifact_id": published["artifact_id"],
                    "artifact_manifest_sha256": published["artifact_manifest_sha256"],
                    "status": "passed",
                    "runtime_path": "native",
                    "fp8_shim_enabled": shim,
                    "nonempty_generations": len(generations),
                    "linear_kernel": kernels[0] if len(kernels) == 1 else None,
                    "server_log_sha256": hashlib.sha256(log).hexdigest(),
                    "smoke_json_sha256": hashlib.sha256(payload).hexdigest(),
                }
            )
    return {
        "schema_version": 1,
        "job": job,
        "source_git_commit": commit,
        "archive_sha256": sha256(path),
        "runtime_versions": versions,
        "native_profile": profile,
        **({"native_shim_sha256": native_shim_hashes(profile)} if profile else {}),
        "variants": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--job", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--profile", choices=NATIVE_PROFILES)
    parser.add_argument("--variants", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]+", args.job) or not re.fullmatch(
        r"[0-9a-f]{40}", args.commit
    ):
        parser.error("use the Slurm job ID and full Git commit SHA")
    if len(set(args.variants)) != len(args.variants):
        parser.error("variant IDs must be unique")
    if args.profile and args.variants[0] != BASELINE:
        parser.error("a custom profile requires a BF16 smoke control first")
    try:
        result = verify_smoke(
            args.archive, args.job, args.commit, args.variants, args.profile
        )
        write_json(args.output, result)
    except (KeyError, OSError, ValueError, tarfile.TarError) as exc:
        parser.exit(1, f"Native smoke evidence rejected: {exc}\n")


if __name__ == "__main__":
    main()
