"""Check artifacts on the Python 3.6 host and benchmark in the vLLM container."""

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

from .size_table import EXPORT, SMOKE, SOURCE

WORKSPACE = Path(__file__).resolve().parent
KDA_SMOKE = WORKSPACE.parent / "report/data/kda-output-native-smoke-4151037.json"
EDF = WORKSPACE.parents[2] / "inference/vllm-apertus2.toml"
SHIM = WORKSPACE.parent / "member_1_quantization/vllm_shim"
NATIVE_SHIM = WORKSPACE / "native_vllm_shim"
NATIVE_PROFILES = (
    "kda_split",
    "kda_convolution",
    "moe_router",
    "moe_experts",
    "kda_decay_output",
)
FP8_MARKER = "W8A16Fp8 is_static_input_scheme coerced to bool"
BASELINE = "baseline-bf16"
VARIANTS = (BASELINE, "attention_qkv-fp8")
NATIVE_BATCHES = (
    ("attention_qkv-fp4",),
    ("attention_gate-fp8", "attention_gate-fp4"),
    ("attention_output-fp8", "attention_output-fp4"),
    ("moe_latent_down-fp8", "moe_latent_down-fp4"),
    ("moe_latent_up-fp8", "moe_latent_up-fp4"),
    ("moe_shared_input-fp8", "moe_shared_input-fp4"),
    ("moe_shared_output-fp8", "moe_shared_output-fp4"),
)
INDEX = "model.safetensors.index.json"
URL = "http://127.0.0.1:8000"
RUNTIME = {"vllm": "0.28.0+apertus2.200556e64", "compressed-tensors": "0.17.0"}
GPU_QUERY = [
    "nvidia-smi",
    "--query-gpu=timestamp,index,name,memory.used,memory.total,utilization.gpu",
    "--format=csv,noheader,nounits",
]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def native_shim_dir(profile):
    return (
        WORKSPACE / "native_decay_shim"
        if profile == "kda_decay_output"
        else NATIVE_SHIM
    )


def native_shim_hashes(profile):
    names = ["sitecustomize.py"]
    if profile != "kda_decay_output":
        names.append("member3_native.py")
    if profile == "kda_convolution":
        names.append("native_conv.py")
    if profile == "moe_experts":
        names.append("native_experts.py")
    return {name: sha256(native_shim_dir(profile) / name) for name in names}


def smoke_evidence(exports, profile=None, require_current_shim=True):
    smoke = (
        {}
        if profile
        else {
            row["variant_id"]: row for row in json.loads(SMOKE.read_bytes())["variants"]
        }
    )
    for path in (
        KDA_SMOKE,
        *sorted(KDA_SMOKE.parent.glob("member3-native-smoke-*.json")),
    ):
        evidence = json.loads(path.read_bytes())
        if evidence.get("native_profile") != profile:
            continue
        if profile and require_current_shim:
            recorded = evidence.get("native_shim_sha256", {})
            if any(
                recorded.get(name) != digest
                for name, digest in native_shim_hashes(profile).items()
            ):
                continue
        for row in evidence["variants"]:
            variant = row["variant_id"]
            published = exports[variant]
            if (
                row["artifact_id"] != published["artifact_id"]
                or row["artifact_manifest_sha256"]
                != published["artifact_manifest_sha256"]
                or row["nonempty_generations"] != 4
                or row["status"] != "passed"
                or row["runtime_path"] != "native"
            ):
                raise ValueError(
                    f"{variant}: invalid native smoke evidence in {path.name}"
                )
            smoke[variant] = {
                **row,
                "job": evidence["job"],
                "fp8_shim_needed": row["fp8_shim_enabled"],
            }
    return smoke


def check_artifacts(root, variants=VARIANTS, profile=None):
    """Read metadata and verify shard readability without loading weight data."""
    evidence = json.loads(EXPORT.read_bytes())
    source = json.loads(SOURCE.read_bytes())["source"]
    exports = {row["variant_id"]: row for row in evidence["variants"]}
    smoke = smoke_evidence(exports, profile)
    if (
        not 2 <= len(variants) <= 3
        or variants[0] != BASELINE
        or len(set(variants)) != len(variants)
    ):
        raise ValueError("select BF16 and one or two distinct native candidates")
    checked = []
    for variant in variants:
        run = smoke.get(variant)
        if not run or run["status"] != "passed" or run["runtime_path"] != "native":
            raise ValueError(f"{variant}: no passing native grouped smoke result")
        published = exports[variant]
        manifest_path = root / variant / "artifact.json"
        manifest_hash = sha256(manifest_path)
        if manifest_hash != published["artifact_manifest_sha256"]:
            raise ValueError(f"{variant}: manifest does not match the published export")
        manifest = json.loads(manifest_path.read_bytes())
        checkpoint = (root / variant / "weights").resolve()
        config_path = checkpoint / "config.json"
        index_path = checkpoint / INDEX
        tokenizer = checkpoint / "tokenizer.json"
        if (
            manifest["artifact_id"] != published["artifact_id"]
            or manifest["source_checkpoint"]["path"] != source
            or manifest["weight_bank"]["manifest_sha256"] != evidence["bank_sha256"]
            or Path(manifest["checkpoint"]["path"]).resolve() != checkpoint
            or sha256(config_path) != manifest["checkpoint"]["config_sha256"]
            or sha256(index_path) != manifest["checkpoint"]["index_sha256"]
            or sha256(tokenizer) != manifest["tokenizer"]["sha256"]
        ):
            raise ValueError(
                f"{variant}: checkpoint, bank or tokenizer differs from manifest"
            )
        index = json.loads(index_path.read_bytes())
        config = json.loads(config_path.read_bytes())
        quantized = variant != BASELINE
        quantization = config.get("quantization_config")
        if (
            index["metadata"]["total_size"] != published["representation_bytes"]
            or bool(quantization) != quantized
            or (quantized and quantization.get("quant_method") != "compressed-tensors")
            or (
                published["format"] == "fp8_e4m3fn"
                and profile not in ("kda_convolution", "moe_experts")
                and not run["fp8_shim_needed"]
            )
            or (variant == BASELINE and not profile and run["fp8_shim_needed"])
        ):
            raise ValueError(
                f"{variant}: size or loader configuration differs from evidence"
            )
        shards = set(index["weight_map"].values())
        if not shards:
            raise ValueError(f"{variant}: empty shard index")
        for shard in sorted(shards):
            path = (checkpoint / shard).resolve()
            if checkpoint not in path.parents or not path.is_file():
                raise ValueError(f"{variant}: invalid shard path: {path}")
            with path.open("rb"):
                pass
        checked.append(
            {
                "variant_id": variant,
                "artifact_id": manifest["artifact_id"],
                "artifact_manifest": str(manifest_path),
                "artifact_manifest_sha256": manifest_hash,
                "model_checkpoint": str(checkpoint),
                "source_checkpoint": source,
                "checkpoint_index_sha256": manifest["checkpoint"]["index_sha256"],
                "checkpoint_config_sha256": manifest["checkpoint"]["config_sha256"],
                "tokenizer_sha256": manifest["tokenizer"]["sha256"],
                "representation_bytes": published["representation_bytes"],
                "quantization_format": published["format"],
                "target_group": published["group_id"],
                "fp8_shim_enabled": run["fp8_shim_needed"],
                "smoke_job": run["job"],
                "expected_runtime_path": "native",
                "indexed_shards": len(shards),
                **({"native_profile": profile} if profile else {}),
            }
        )
    if len({artifact["tokenizer_sha256"] for artifact in checked}) != 1:
        raise ValueError("candidate and baseline tokenizer hashes differ")
    return checked


def verify_native_log(log, variant, uses_shim, profile=None):
    quantized = variant != BASELINE
    if (
        "dequantize-on-load active" in log
        or (FP8_MARKER in log) != uses_shim
        or quantized
        and "quantization=compressed-tensors" not in log
        or profile
        and f"[member3-native] profile active: {profile}" not in log
        or profile
        and quantized
        and f"[member3-native] {profile} " not in log
    ):
        raise ValueError(
            f"{variant}: server log does not confirm the expected native loader"
        )
    if profile == "moe_experts" and quantized:
        stage = "w13" if variant.startswith("moe_expert_input-") else "w2"
        bits = 8 if variant.endswith("-fp8") else 4
        layers = set(
            re.findall(
                rf"\[member3-native\] moe_experts (\S+): {stage}, {bits}-bit tiles",
                log,
            )
        )
        if len(layers) != 39:
            raise ValueError(
                f"{variant}: expected packed {stage} evidence for 39 MoE layers"
            )


def write_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")


def wait_ready(server):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + 1900
    while server.poll() is None and time.monotonic() < deadline:
        try:
            with opener.open(f"{URL}/health", timeout=3) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(2)
    raise RuntimeError("vLLM failed to become healthy; see server.log")


def stop_server(server):
    try:
        os.killpg(server.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        server.wait(timeout=20)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(server.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    server.wait()


def run_variant(out, artifact, context, help_text):
    from ..benchmarking import plan, summarize

    out.mkdir()
    variant = artifact["variant_id"]
    uses_shim = artifact["fp8_shim_enabled"]
    profile = artifact.get("native_profile")
    checkpoint = artifact["model_checkpoint"]
    spec = plan.BenchmarkSpec(
        experiment_id=f"{context['slurm_job_id']}-{variant}",
        model="chonk",
        tokenizer=context["tokenizer"],
        server_url=URL,
        checkpoint=checkpoint,
        output_dir=str(out),
        quantization_format=artifact["quantization_format"],
        target_modules=artifact["target_group"] or "none",
        config_sha256=context["config_sha256"],
    )
    benchmark = plan.build_plan(spec, help_text)
    plan.write_plan(benchmark, out / "benchmark-plan.json")
    command = [
        "vllm",
        "serve",
        checkpoint,
        "--tokenizer",
        spec.tokenizer,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--served-model-name",
        spec.model,
        "--tensor-parallel-size",
        "1",
        "--data-parallel-size",
        "4",
        "--data-parallel-size-local",
        "4",
        "--enable-expert-parallel",
        "--all2all-backend",
        "allgather_reducescatter",
        "--dtype",
        "bfloat16",
        "--trust-remote-code",
        "--max-model-len",
        str(spec.sequence_length),
        "--gpu-memory-utilization",
        "0.90",
        "--moe-backend",
        "triton",
        "--max-num-seqs",
        "8",
        "--max-num-batched-tokens",
        "512",
        "--seed",
        str(spec.seed),
        "--no-enable-prefix-caching",
    ]
    manifest = {
        **context,
        **artifact,
        "experiment_id": spec.experiment_id,
        "repetitions": spec.repetitions,
        "server_command": command,
        "dequantize_on_load": False,
        "runtime_help_sha256": benchmark["runtime_help_sha256"],
    }
    if profile:
        cache_dir = f"/tmp/cs433-member3-{context['slurm_job_id']}-{variant}"
        manifest["compile_cache"] = {
            "VLLM_CACHE_ROOT": f"{cache_dir}/vllm",
            "TORCHINDUCTOR_CACHE_DIR": f"{cache_dir}/inductor",
            "TRITON_CACHE_DIR": f"{cache_dir}/triton",
            "TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE": "0",
        }
    write_json(out / "benchmark-manifest.json", manifest)
    write_json(out / "runtime-versions.json", context["runtime_versions"])
    server_env = os.environ.copy()
    server_env.pop("CHONK_MEMBER3_NATIVE_PROFILE", None)
    if profile:
        server_env["CHONK_MEMBER3_NATIVE_PROFILE"] = profile
        server_env["PYTHONPATH"] = str(native_shim_dir(profile))
        server_env.update(manifest["compile_cache"])
    elif uses_shim:
        server_env["PYTHONPATH"] = str(SHIM)
    else:
        server_env.pop("PYTHONPATH", None)
    server_env.pop("CHONK_DEQUANT_MAP", None)
    server_env["VLLM_ENGINE_READY_TIMEOUT_S"] = "1800"

    with (out / "server.log").open("wb") as log:
        started = time.monotonic()
        server = subprocess.Popen(
            command,
            env=server_env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            wait_ready(server)
            ready_seconds = time.monotonic() - started
            memory_path = out / f"gpu-memory-{os.uname().nodename}-0.log"
            with memory_path.open("wb") as memory_log:
                subprocess.run(GPU_QUERY, check=True, stdout=memory_log, timeout=15)
                sampler = subprocess.Popen([*GPU_QUERY, "-l", "1"], stdout=memory_log)
                try:
                    codes = plan.execute_plan(benchmark, execute=True)
                    if codes != [0] * spec.repetitions or sampler.poll() is not None:
                        raise RuntimeError(f"benchmark or GPU sampler failed: {codes}")
                finally:
                    sampler.terminate()
                    sampler.wait(timeout=15)
        finally:
            stop_server(server)

    server_log = (out / "server.log").read_text(errors="replace")
    verify_native_log(server_log, variant, uses_shim, profile)
    summary = summarize.summarize(out / "benchmark-manifest.json", out)
    required = [
        f"{stat}_{metric}_ms"
        for metric in ("ttft", "itl", "e2el")
        for stat in ("median", "p95", "p99")
    ]
    errors = summary["errors"]
    if len(summary["gpu_memory"]["per_gpu_peak_mib"]) != 4:
        errors.append("GPU sampler did not record all four devices")
    for record in summary["runs"]:
        path = Path(record["raw_json"]["path"])
        record["artifact_id"] = artifact["artifact_id"]
        record["runtime_path"] = "native"
        record["slurm_job_id"] = context["slurm_job_id"]
        record["logical_weight_bytes"] = artifact["representation_bytes"]
        record["sequence_length"] = spec.sequence_length
        record["batch_size"] = spec.max_concurrency
        record["quantization_granularity"] = {
            "bf16": "none",
            "fp8_e4m3fn": "block",
            "mxfp4_e2m1": "group",
        }[spec.quantization_format]
        record["calibration_method"] = "none"
        if record["status"] != "completed":
            continue
        result = json.loads(path.read_bytes())
        record["latency_percentiles_ms"] = {
            field: result.get(field) for field in required
        }
        if (
            result.get("completed") != spec.num_prompts
            or result.get("total_output_tokens")
            != spec.num_prompts * spec.output_length
            or None in record["latency_percentiles_ms"].values()
        ):
            errors.append(
                f"unmatched workload or missing latency measurements: {path.name}"
            )
    if errors:
        summary["status"] = "failed"
    write_json(out / "summary.json", summary)
    if summary["status"] != "completed":
        raise RuntimeError(f"incomplete benchmark evidence: {out}")
    write_json(
        out / "benchmark-status.json",
        {
            "status": "completed",
            "slurm_job_id": context["slurm_job_id"],
            "startup_to_ready_seconds": ready_seconds,
            "runtime_path": "native",
        },
    )


def run(out, artifacts):
    from importlib.metadata import version

    from ..benchmarking import plan

    plan.validate_execution_authorization(execute=True)
    if os.environ.get("SLURM_JOB_NUM_NODES") != "1":
        raise RuntimeError("the pilot requires a one-node allocation")
    versions = {name: version(name) for name in (*RUNTIME, "torch")}
    if {name: versions[name] for name in RUNTIME} != RUNTIME or not versions[
        "torch"
    ].startswith("2.13.0a0"):
        raise RuntimeError(f"unexpected container runtime: {versions}")
    gpu_names = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        text=True,
        timeout=15,
    ).splitlines()
    if len(gpu_names) != 4 or any("GH200" not in name for name in gpu_names):
        raise RuntimeError(f"the pilot requires four GH200 GPUs, found {gpu_names}")
    serve_help = subprocess.check_output(
        ["vllm", "serve", "--help=all"], text=True, timeout=120
    )
    bench_help = subprocess.check_output(
        ["vllm", "bench", "serve", "--help=all"], text=True, timeout=120
    )
    (out / "vllm-serve-help.txt").write_text(serve_help, encoding="utf-8")
    (out / "vllm-bench-help.txt").write_text(bench_help, encoding="utf-8")
    plan.validate_runtime_help(bench_help)
    if "--no-enable-prefix-caching" not in serve_help:
        raise RuntimeError("pinned vLLM must support disabling prefix caching")
    context = {
        "source_git_commit": os.environ["PILOT_GIT_COMMIT"],
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "slurm_account": os.environ.get("SLURM_JOB_ACCOUNT"),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
        "config_sha256": sha256(Path(__file__)),
        "uv_lock_sha256": sha256(EDF.parents[1] / "uv.lock"),
        "batch_script_sha256": sha256(WORKSPACE / "pilot.sbatch"),
        "container_edf_sha256": sha256(EDF),
        "container_image_digest": re.search(
            r"sha256:[0-9a-f]{64}", EDF.read_text()
        ).group(),
        "fp8_shim_sha256": sha256(SHIM / "sitecustomize.py"),
        "nodes": 1,
        "gpus_per_node": 4,
        "gpu_names": gpu_names,
        "runtime_versions": versions,
        "tokenizer": artifacts[0]["model_checkpoint"],
    }
    if artifacts[0].get("native_profile"):
        context["native_shim_sha256"] = native_shim_hashes(
            artifacts[0]["native_profile"]
        )
    for artifact in artifacts:
        run_variant(out / artifact["variant_id"], artifact, context, bench_help)
    write_json(
        out / "pair-status.json", {"status": "completed", "artifacts": artifacts}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--execute", type=Path, metavar="RESULT_DIR")
    parser.add_argument("--native-profile", choices=NATIVE_PROFILES)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--variants",
        nargs="+",
        metavar="VARIANT",
        help="one or two native quantized candidates (BF16 is included automatically)",
    )
    selection.add_argument(
        "--matrix-index",
        type=int,
        choices=range(len(NATIVE_BATCHES)),
        help="index of a predefined native batch (BF16 is included automatically)",
    )
    args = parser.parse_args()
    try:
        candidates = args.variants
        if args.matrix_index is not None:
            candidates = NATIVE_BATCHES[args.matrix_index]
        variants = (BASELINE, *candidates) if candidates else VARIANTS
        artifacts = check_artifacts(
            args.artifact_root.resolve(), variants, args.native_profile
        )
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Artifact preflight failed: {exc}\n")
    if args.execute is None:
        print(json.dumps(artifacts, indent=2))
    else:
        run(args.execute.resolve(), artifacts)


if __name__ == "__main__":
    main()
