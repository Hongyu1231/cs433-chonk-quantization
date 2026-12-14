"""Plan the 37 variants and run one row inside an already allocated GPU job."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import signal
import socket
import subprocess
import time
import tomllib
from pathlib import Path

from ..member_1_quantization.smoke_client import _wait
from .grouped import BASELINE, INDEX, VARIANTS, verify_artifact
from .quality_data import load_frozen, read_config, sha256, write_json
from .run_quality import run_quality

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SHIM = HERE.parent / "member_1_quantization" / "vllm_shim"
EDF = REPO / "inference/vllm-apertus2.toml"
SERVER_FLAGS = [
    "--tensor-parallel-size", "1", "--data-parallel-size", "4", "--data-parallel-size-local", "4",
    "--enable-expert-parallel", "--all2all-backend", "allgather_reducescatter", "--dtype", "bfloat16",
    "--trust-remote-code", "--max-model-len", "4096", "--gpu-memory-utilization", "0.90",
    "--moe-backend", "triton", "--max-num-seqs", "8", "--max-num-batched-tokens", "512",
]
BACKEND = "vllm_prompt_logprobs"


def runtime_signature() -> dict:
    paths = sorted(HERE.glob("*.py")) + sorted(SHIM.glob("*.py"))
    code = hashlib.sha256("".join(sha256(path) for path in paths).encode()).hexdigest()
    return {
        "container_image": tomllib.loads(EDF.read_text(encoding="utf-8"))["image"],
        "container_edf_sha256": sha256(EDF), "code_sha256": code, "server_flags": SERVER_FLAGS,
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("vllm", "torch", "compressed-tensors", "tokenizers")
        },
    }


def resolve_runtime(artifact: dict, weights: Path, view_root: Path) -> tuple[Path, Path | None, str]:
    compatibility = artifact["loader_compatibility"]["status"]
    if compatibility == "unverified":
        return weights, None, "native"
    if compatibility != "adapter_required":
        raise ValueError(f"Unsupported artifact loader compatibility {compatibility}")
    model_dir = view_root / artifact["variant_id"]
    map_path = model_dir / "member1-dequant-map.json"
    mapping = read_config(map_path)
    if (mapping["artifact_id"], mapping["variant_id"], mapping["adapter"]) != (
        artifact["artifact_id"], artifact["variant_id"], "dequantize_on_load_bf16"
    ):
        raise ValueError("Runtime view belongs to a different artifact")
    expected_config = read_config(weights / "config.json")
    expected_config.pop("quantization_config")
    if read_config(model_dir / "config.json") != expected_config:
        raise ValueError("Unexpected adapter model configuration")
    for filename in (INDEX, "tokenizer.json"):
        if sha256(model_dir / filename) != sha256(weights / filename):
            raise ValueError(f"Adapter view {filename} differs from the grouped artifact")
    tensor_map = read_config(weights / INDEX)["weight_map"]
    expected_tensors = {name.removesuffix(".weight_scale") for name in tensor_map if name.endswith(".weight_scale")}
    if set(mapping["tensors"]) != expected_tensors or any(
        value["format"] != artifact["precision"] for value in mapping["tensors"].values()
    ):
        raise ValueError("Runtime view dequantization map differs from the exported tensors")
    for shard in set(tensor_map.values()):
        if (model_dir / shard).resolve(strict=True) != (weights / shard).resolve(strict=True):
            raise ValueError(f"Adapter view references an unexpected weights shard: {shard}")
    return model_dir, map_path, "dequantize_on_load_bf16"


def check_baseline(path: Path, artifact: dict, config: Path, runtime: dict) -> dict:
    baseline = read_config(path)
    if (
        baseline["status"] != "completed" or baseline["variant_id"] != BASELINE
        or baseline["evaluation_config_sha256"] != sha256(config)
        or baseline["weight_bank_sha256"] != artifact["weight_bank"]["manifest_sha256"]
        or baseline["source_checkpoint"] != artifact["source_checkpoint"]
        or baseline["runtime"] != runtime
    ):
        raise ValueError("Complete the grouped BF16 baseline with the same dataset, weight bank and runtime first")
    return baseline


def inspect_variant(
    variant: str, artifact_root: Path, view_root: Path, config: dict,
) -> tuple[Path, dict, Path, Path | None, str]:
    manifest = artifact_root / variant / "artifact.json"
    artifact = verify_artifact(manifest, variant)
    report = read_config(manifest.parent / "validation/validation-report.json")
    if (report["status"], report["artifact_id"], report["artifact_manifest_sha256"]) != (
        "passed", artifact["artifact_id"], sha256(manifest)
    ):
        raise ValueError(f"Static validation does not match {variant}")
    if (
        artifact["tokenizer"]["sha256"] != config["tokenizer"]["sha256"]
        or artifact["source_checkpoint"]["revision"] != config["tokenizer"]["revision"]
    ):
        raise ValueError(f"{variant} differs from the frozen tokenizer or source revision")
    model_dir, dequant_map, loader_mode = resolve_runtime(artifact, manifest.parent / "weights", view_root)
    return manifest, artifact, model_dir, dequant_map, loader_mode


def run_variant(variant: str, artifact_root: Path, view_root: Path, config_path: Path, root: Path) -> Path:
    job_id = os.environ["SLURM_JOB_ID"]
    runtime = runtime_signature()
    config, _ = load_frozen(config_path)
    if config["tokenization"]["server_context_length"] != 4096:
        raise ValueError("The grouped loader is pinned to a 4096-token server context")
    manifest, artifact, model_dir, dequant_map, loader_mode = inspect_variant(
        variant, artifact_root, view_root, config
    )
    published = root / variant / "quality.json"
    if published.exists():
        previous = read_config(published)
        if (previous["status"], previous["artifact_manifest_sha256"], previous["evaluation_config_sha256"],
            previous["runtime"]) != ("completed", sha256(manifest), sha256(config_path), runtime):
            raise ValueError(f"Existing result has different inputs: {published}; use a fresh results root")
        return published
    baseline = None
    if variant != BASELINE:
        baseline = check_baseline(root / BASELINE / "quality.json", artifact, config_path, runtime)

    attempt = published.parent / "attempts" / f"{job_id}-{time.time_ns()}"
    attempt.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url, model = f"http://127.0.0.1:{port}", f"chonk-{variant}"
    server = [
        "vllm", "serve", str(model_dir), "--host", "127.0.0.1", "--port", str(port),
        "--served-model-name", model, *SERVER_FLAGS,
    ]
    profile = attempt / "loader_profile.json"
    runtime_details = {
        "model_directory": str(model_dir), "command": server,
        "dequant_map_sha256": sha256(dequant_map) if dequant_map else None,
        "served_config_sha256": sha256(model_dir / "config.json"),
        "static_validation_report_sha256": sha256(manifest.parent / "validation/validation-report.json"),
        "server_log": str((attempt / "server.log").resolve()),
    }
    write_json(profile, {
        "backend": BACKEND, "artifact_id": artifact["artifact_id"], "variant_id": variant,
        "loader_mode": loader_mode, "server_context_length": 4096, "model_dir": str(model_dir),
        "model": model, "endpoint": url, "runtime": runtime, "server_runtime": runtime_details,
    })
    environment = {
        **os.environ, "PYTHONPATH": os.pathsep.join((str(SHIM), str(REPO), os.environ.get("PYTHONPATH", ""))),
        "CHONK_DEQUANT_MAP": str(dequant_map) if dequant_map else "",
        "VLLM_ENGINE_READY_TIMEOUT_S": "1800",
    }
    with (attempt / "server.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(server, env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            _wait(url, process.pid, 2400)
            result_path = run_quality(manifest, profile, config_path, attempt / "quality")
        finally:
            # Stop the server and every worker in its process group.
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=30)
            except ProcessLookupError:
                process.wait()
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    result = read_config(result_path)
    if baseline is not None and any(
        result[key] != baseline[key] for key in ("scoring_input_sha256", "scored_tokens")
    ):
        raise ValueError("Variant and BF16 baseline did not score identical tokens and contexts")
    try:
        os.link(result_path, published)
    except FileExistsError:
        winner = read_config(published)
        if any(winner.get(key) != result[key] for key in (
            "artifact_manifest_sha256", "evaluation_config_sha256", "scoring_input_sha256", "runtime"
        )):
            raise ValueError(f"A concurrent attempt published results for different inputs: {published}") from None
    return published


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Print the BF16 row followed by the 36 array rows")
    plan.add_argument("--json", action="store_true")
    verify = commands.add_parser("verify", help="Check grouped artifacts and views without launching vLLM")
    run = commands.add_parser("run")
    selection = run.add_mutually_exclusive_group(required=True)
    selection.add_argument("--variant", choices=VARIANTS)
    selection.add_argument("--array-index", type=int, choices=range(1, len(VARIANTS)))
    for command in (verify, run):
        for option in ("artifacts", "views", "config"):
            command.add_argument(f"--{option}", type=Path, required=True)
    run.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "plan":
        if args.json:
            print(json.dumps([{"index": index, "variant_id": variant} for index, variant in enumerate(VARIANTS)], indent=2))
        else:
            for index, variant in enumerate(VARIANTS):
                print(f"{index:02d}\t{variant}")
        return
    if args.command == "verify":
        config, _ = load_frozen(args.config)
        source = None
        bank = None
        for variant in VARIANTS:
            _, artifact, _, _, mode = inspect_variant(variant, args.artifacts, args.views, config)
            if variant == BASELINE:
                source = artifact["source_checkpoint"]
                bank = artifact["weight_bank"]["manifest_sha256"]
            if artifact["source_checkpoint"] != source or artifact["weight_bank"]["manifest_sha256"] != bank:
                raise ValueError(f"{variant} does not share the BF16 weight bank and source checkpoint")
            print(f"{variant}\t{artifact['artifact_id']}\t{mode}")
        return
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Run this command inside the GPU allocation")
    variant = args.variant or VARIANTS[args.array_index]
    print(run_variant(variant, *(getattr(args, option).resolve() for option in ("artifacts", "views", "config", "results"))))


if __name__ == "__main__":
    main()
