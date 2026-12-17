"""Render and run a controlled Chonk BF16 serving benchmark.

``render`` only writes reviewable scripts. ``run`` is intended to be called by
the generated batch wrapper inside an existing allocation; it starts the
already-rendered vLLM server as a child, waits for health, runs the upstream
benchmark client in the selected container, and cleans up only its own children.
It never submits Slurm work.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import ProxyHandler, build_opener

import yaml

from experiments.chonk_quantization.benchmarking.plan import (
    BenchmarkPlanError,
    validate_execution_authorization,
    validate_runtime_help,
)


class OrchestrationError(RuntimeError):
    """The benchmark orchestration could not start or complete safely."""


_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
_SERVER_URL = re.compile(r"Server URL:\s*(https?://\S+)")
_PREFIX_CACHE_FLAG = "--no-enable-prefix-caching"
_DIRECT_HTTP_OPENER = build_opener(ProxyHandler({}))


@dataclasses.dataclass(frozen=True)
class RenderInputs:
    experiment_id: str
    model: Path
    checkpoint: Path
    tokenizer: Path
    container_edf: Path
    repo_root: Path
    scratch_root: Path
    output_dir: Path
    results_dir: Path
    config: Path
    account: str
    partition: str
    host_python: str
    reservation: str = ""
    max_model_len: int = 4096
    time_limit: str = "01:00:00"


def _absolute_existing(path_value: str, *, label: str, directory: bool | None = None) -> Path:
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        raise OrchestrationError(f"{label} must be an absolute path: {path}")
    if not path.exists():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    if directory is True and not path.is_dir():
        raise OrchestrationError(f"{label} must be a directory: {path}")
    if directory is False and not path.is_file():
        raise OrchestrationError(f"{label} must be a file: {path}")
    return path.resolve()


def _absolute_output(path_value: str, *, label: str) -> Path:
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        raise OrchestrationError(f"{label} must be an absolute path: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve()


def _validate_config(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise OrchestrationError(f"benchmark config must be a mapping: {path}")
    expected = {
        "experiment": "hf_bf16_control",
        "backend": "vllm",
        "quantization_format": "bf16",
        "comparison_family": "hf_weight_only",
    }
    wrong = {key: value.get(key) for key, expected_value in expected.items() if value.get(key) != expected_value}
    if wrong:
        raise OrchestrationError(
            "orchestration is restricted to the HF BF16 control config; mismatches: "
            + repr(wrong)
        )
    if value.get("status") != "render_only":
        raise OrchestrationError("HF BF16 control config must remain render_only")
    return value


def _validate_inputs(inputs: RenderInputs) -> dict[str, Any]:
    if not _IDENTIFIER.fullmatch(inputs.experiment_id):
        raise OrchestrationError("experiment_id must contain only letters, digits, '.', '_' or '-'")
    if not inputs.account or any(char.isspace() for char in inputs.account):
        raise OrchestrationError("account must be a confirmed Slurm account")
    if not inputs.partition or any(char.isspace() for char in inputs.partition):
        raise OrchestrationError("partition must be a concrete Slurm partition")
    if not inputs.host_python.strip() or any(char in inputs.host_python for char in "\r\n"):
        raise OrchestrationError("host_python must be a concrete Python 3.13 command/path")
    if inputs.max_model_len <= 0:
        raise OrchestrationError("max_model_len must be positive")
    if inputs.time_limit != "01:00:00":
        raise OrchestrationError("this baseline wrapper is limited to a one-hour time limit")
    config = _validate_config(inputs.config)
    if (config.get("node_count"), config.get("gpus_per_node"), config.get("sequence_length")) != (4, 4, inputs.max_model_len):
        raise OrchestrationError("HF control resources/context differ from the reviewed four-node recipe")
    if int(config.get("sequence_length", 0)) != inputs.max_model_len:
        raise OrchestrationError("server max_model_len must equal the control sequence_length")
    if int(config.get("batch_size", 0)) != 8:
        raise OrchestrationError("the baseline server requires control batch_size=8")
    if int(config.get("max_num_batched_tokens", 0)) != 512:
        raise OrchestrationError("the baseline server requires max_num_batched_tokens=512")
    for path, label in (
        (inputs.model, "model checkpoint directory"),
        (inputs.checkpoint, "selected checkpoint path"),
        (inputs.tokenizer, "tokenizer path"),
        (inputs.container_edf, "container EDF"),
        (inputs.repo_root, "repository root"),
        (inputs.scratch_root, "scratch root"),
    ):
        if not path.is_absolute() or not path.exists():
            raise OrchestrationError(f"{label} must be an existing absolute path: {path}")
    if not inputs.model.is_dir() or not inputs.checkpoint.is_dir() or not inputs.tokenizer.exists():
        raise OrchestrationError("model/checkpoint must be directories and tokenizer must exist")
    if not inputs.container_edf.is_file():
        raise OrchestrationError(f"container EDF must be a file: {inputs.container_edf}")
    return config


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_new(path: Path, content: str) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite rendered artifact: {path}")
    path.write_text(content, encoding="utf-8", newline="\n")


def _server_and_wrapper(inputs: RenderInputs, server_script: Path, manifest: Path) -> str:
    repo = shlex.quote(str(inputs.repo_root))
    host_python = shlex.quote(inputs.host_python)
    manifest_path = shlex.quote(str(manifest))
    output_dir = shlex.quote(str(inputs.output_dir))
    return f'''#!/usr/bin/env bash
# Reviewable only: this wrapper never calls sbatch.
# To execute inside a one-hour 4-node allocation:
#   bash {output_dir}/benchmark.sbatch --execute
# The script refuses to run without the CLI flag, CS433_BENCHMARK_APPROVED=1,
# and SLURM_JOB_ID.
#SBATCH --job-name={inputs.experiment_id}-benchmark
#SBATCH --account={inputs.account}
#SBATCH --partition={inputs.partition}
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=288
#SBATCH --mem=800G
#SBATCH --time=01:00:00
#SBATCH --exclusive
#SBATCH --output={inputs.output_dir / "benchmark-%j.out"}
#SBATCH --error={inputs.output_dir / "benchmark-%j.err"}

set -euo pipefail
if [[ "${{1:-}}" != "--execute" ]]; then
  echo 'Refusing benchmark: pass --execute after reviewing the rendered scripts.' >&2
  exit 2
fi
shift
: "${{CS433_BENCHMARK_APPROVED:?Set CS433_BENCHMARK_APPROVED=1 to confirm this GPU run}}"
: "${{SLURM_JOB_ID:?Run only inside an existing Slurm allocation}}"
if [[ "$CS433_BENCHMARK_APPROVED" != "1" ]]; then
  echo 'Refusing benchmark: CS433_BENCHMARK_APPROVED must equal 1.' >&2
  exit 2
fi
cd {repo}
exec {host_python} -m experiments.chonk_quantization.benchmarking.orchestrate run \
  --execute --manifest {manifest_path}
'''


def _render_server(inputs: RenderInputs, config: dict[str, Any]) -> str:
    """Render the server child with the lab launcher, separately from our wrapper."""
    # Importing the existing launcher keeps all server-specific vLLM settings in
    # inference/chonk_vllm.py. These environment values are concrete for render.
    from tools.inference.vllm_server import render as render_server

    from inference.chonk_vllm import build_config

    runtime_env = {
        "CONTAINER_EDF": str(inputs.container_edf),
        "SCRATCH": str(inputs.scratch_root),
        "SLURM_ACCOUNT": inputs.account,
        "SLURM_PARTITION": inputs.partition,
        "SLURM_RESERVATION": inputs.reservation,
        "INFERENCE_SLURM_TIME": inputs.time_limit,
        "INFERENCE_LOG_DIR": str(inputs.output_dir / "server-logs"),
        "VLLM_NODES": "4",
        "VLLM_MAX_MODEL_LEN": str(inputs.max_model_len),
        "VLLM_MEMORY": "800G",
        "VLLM_GPU_MEMORY_UTILIZATION": "0.95",
        "SERVED_MODEL_NAME": "chonk",
        "FP8": "0",
    }
    original = os.environ.copy()
    try:
        os.environ.update(runtime_env)
        server_config = build_config(str(inputs.model), inputs.max_model_len)
        # Keep repeated random requests from reusing prompt KV blocks.  The
        # Spellbook flag adapter omits False-valued options, so this explicit
        # negative option is intentional.  ``run_manifest`` probes the actual
        # image's ``vllm serve --help=all`` before starting this script and
        # refuses the run if the pinned custom CLI does not advertise it.
        server_config.vllm_args["no_enable_prefix_caching"] = True
        server_config.vllm_args["seed"] = int(config.get("seed", 1234))
        server_config.vllm_args["max_num_seqs"] = int(config["batch_size"])
        server_config.vllm_args["max_num_batched_tokens"] = int(config["max_num_batched_tokens"])
        server_config.name = f"{inputs.experiment_id}-server"
        server_config.log_dir = str(inputs.output_dir / "server-logs")
        return render_server(server_config)
    finally:
        os.environ.clear()
        os.environ.update(original)


def render_artifacts(inputs: RenderInputs) -> dict[str, Path]:
    """Render server child, one-hour wrapper, and immutable metadata."""
    config = _validate_inputs(inputs)
    inputs.output_dir.mkdir(parents=True, exist_ok=True)
    inputs.results_dir.mkdir(parents=True, exist_ok=True)
    server_script_text = _render_server(inputs, config)

    server_script = inputs.output_dir / "server-child.sbatch"
    wrapper = inputs.output_dir / "benchmark.sbatch"
    manifest = inputs.output_dir / "benchmark-manifest.json"
    metadata = {
        "schema_version": 1,
        "status": "rendered",
        "experiment_id": inputs.experiment_id,
        "comparison_family": config["comparison_family"],
        "quantization_format": config["quantization_format"],
        "model_checkpoint": str(inputs.checkpoint),
        "tokenizer": str(inputs.tokenizer),
        "training_token_count": None,
        "training_token_count_status": "unverified",
        "container_edf": str(inputs.container_edf),
        "container_edf_sha256": _sha256(inputs.container_edf),
        "scratch_root": str(inputs.scratch_root),
        "home": os.environ.get("HOME", str(Path.home())),
        "repository_root": str(inputs.repo_root),
        "config": str(inputs.config),
        "config_sha256": _sha256(inputs.config),
        "account": inputs.account,
        "partition": inputs.partition,
        "nodes": 4,
        "gpus_per_node": 4,
        "repetitions": int(config.get("repetitions", 3)),
        "server_seed": int(config.get("seed", 1234)),
        "time_limit": inputs.time_limit,
        "host_python": inputs.host_python,
        "server_script": str(server_script),
        "wrapper_script": str(wrapper),
        "results_dir": str(inputs.results_dir),
        "runtime_help_path": str(inputs.results_dir / "vllm-bench-help.txt"),
        "server_help_path": str(inputs.results_dir / "vllm-serve-help.txt"),
        "prefix_cache_flag": _PREFIX_CACHE_FLAG,
        "benchmark_client": "vllm bench serve via experiments.chonk_quantization.benchmarking.plan",
        "source_git_commit": _git_commit(inputs.repo_root),
        "notes": [
            "HF BF16 control only; this is not the native mixed BF16/FP8 checkpoint.",
            "The supplied model checkpoint's training-token count is not asserted here.",
            "Prefix caching is disabled to prevent repeated fixed-seed prompts from hitting a KV prefix cache.",
            "Client max_concurrency=8 is a global cap; server max_num_seqs=8 remains per engine.",
            "No benchmark values exist until a run produces raw JSON.",
        ],
    }
    _write_new(server_script, server_script_text)
    metadata["server_script_sha256"] = _sha256(server_script)
    _write_new(manifest, json.dumps(metadata, indent=2) + "\n")
    _write_new(wrapper, _server_and_wrapper(inputs, server_script, manifest))
    for path in (server_script, wrapper):
        path.chmod(path.stat().st_mode | 0o111)
    return {"server": server_script, "wrapper": wrapper, "manifest": manifest}


def _git_commit(repo_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _read_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("status") != "rendered":
        raise OrchestrationError("manifest is not a rendered benchmark manifest")
    return value


def _container_environment(manifest: dict[str, Any]) -> dict[str, str]:
    """Build the image-step environment without leaking the host Python env."""
    environment = os.environ.copy()
    for key in ("VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH"):
        environment.pop(key, None)
    scratch = str(manifest.get("scratch_root", environment.get("SCRATCH", "")))
    home = str(manifest.get("home", environment.get("HOME", "")))
    if not scratch or not home:
        raise OrchestrationError("SCRATCH and HOME are required for container mounts")
    environment["SCRATCH"] = scratch
    environment["HOME"] = home
    return environment


def _container_mounts(manifest: dict[str, Any], environment: dict[str, str]) -> str:
    scratch = environment["SCRATCH"]
    home = environment["HOME"]
    return f"{scratch}:{scratch},{home}:{home},/capstor:/capstor,/iopsstor:/iopsstor,/ritom:/ritom"


def _probe_runtime(manifest: dict[str, Any], environment: dict[str, str]) -> tuple[Path, Path]:
    """Probe both benchmark and server flags before loading the checkpoint."""
    repo = Path(str(manifest["repository_root"]))
    results = Path(str(manifest["results_dir"]))
    edf = Path(str(manifest["container_edf"]))
    help_path = Path(str(manifest.get("runtime_help_path", results / "vllm-bench-help.txt")))
    server_help_path = Path(str(manifest.get("server_help_path", results / "vllm-serve-help.txt")))
    versions_path = results / "runtime-versions.json"
    probe_log = results / "runtime-probe.log"
    for path in (help_path, server_help_path, versions_path, probe_log):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite runtime help artifact: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
    mounts = _container_mounts(manifest, environment)
    version_code = '''import importlib.metadata as m,json,platform,sys
import torch
versions={"python":sys.version,"architecture":platform.machine(),"torch_cuda_runtime":torch.version.cuda}
versions["cuda_available"]=torch.cuda.is_available()
if not versions["cuda_available"]: raise SystemExit("CUDA unavailable in selected vLLM image")
value=torch.ones(16,device="cuda")+1
torch.cuda.synchronize()
if value.sum().item()!=32: raise SystemExit("CUDA arithmetic check failed")
versions["cuda_small_tensor_check"]="passed"
versions["cuda_device_name"]=torch.cuda.get_device_name(0)
for name in ("torch","vllm","transformer-engine","transformers","triton","compressed-tensors"):
    try: versions[name]=m.version(name)
    except m.PackageNotFoundError: versions[name]=None
print(json.dumps(versions,indent=2))
'''
    shell = " ".join(
        [
            "set -euo pipefail;",
            "unset VIRTUAL_ENV PYTHONHOME PYTHONPATH;",
            f"cd {shlex.quote(str(repo))};",
            (
                "python -m experiments.chonk_quantization.benchmarking.plan probe "
                f"--output {shlex.quote(str(help_path))};"
            ),
            f"vllm serve --help=all > {shlex.quote(str(server_help_path))} 2>&1;",
            f"python -c {shlex.quote(version_code)} > {shlex.quote(str(versions_path))};",
        ]
    )
    command = [
        "srun",
        "--overlap",
        "--exact",
        "--nodes=1",
        "--ntasks=1",
        "--cpus-per-task=4",
        "--gpus-per-task=1",
        "--mem=800G",
        "--network=disable_rdzv_get",
        f"--environment={edf}",
        f"--container-mounts={mounts}",
        "bash",
        "-c",
        shell,
    ]
    completed = subprocess.run(
        command,
        cwd=repo,
        env=environment,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    with probe_log.open("x", encoding="utf-8") as stream:
        stream.write(completed.stdout or "")
    if completed.returncode:
        raise subprocess.CalledProcessError(completed.returncode, command, output=completed.stdout)
    if not help_path.is_file() or not help_path.read_text(encoding="utf-8").strip():
        raise OrchestrationError(f"benchmark runtime probe wrote no usable help: {help_path}")
    if not server_help_path.is_file() or not server_help_path.read_text(encoding="utf-8").strip():
        raise OrchestrationError(f"server runtime probe wrote no usable help: {server_help_path}")
    validate_runtime_help(help_path.read_text(encoding="utf-8"))
    validate_runtime_help(
        server_help_path.read_text(encoding="utf-8"),
        required=(_PREFIX_CACHE_FLAG,),
    )
    return help_path, server_help_path


def _terminate_group(process: subprocess.Popen[str] | None, *, timeout: float = 20.0) -> None:
    if process is None or process.poll() is not None:
        return
    killpg = getattr(os, "killpg", None)
    sigterm = getattr(signal, "SIGTERM", None)
    sigkill = getattr(signal, "SIGKILL", None)
    try:
        if killpg is None or sigterm is None:
            process.terminate()
        else:
            killpg(process.pid, sigterm)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            if killpg is None or sigkill is None:
                process.kill()
            else:
                killpg(process.pid, sigkill)
        process.wait(timeout=10)


def _server_url_from_log(log_path: Path) -> str | None:
    if not log_path.is_file():
        return None
    matches = _SERVER_URL.findall(log_path.read_text(encoding="utf-8", errors="replace"))
    return matches[-1].rstrip("/") if matches else None


def _wait_for_health(process: subprocess.Popen[str], log_path: Path, timeout: float) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
            raise OrchestrationError(f"server child exited with {process.returncode}:\n{tail}")
        url = _server_url_from_log(log_path)
        if url:
            try:
                # Cluster node addresses must not be sent through a user's
                # inherited HTTP proxy; bypass it per request only.
                with _DIRECT_HTTP_OPENER.open(url + "/health", timeout=5) as response:
                    if response.status == 200:
                        return url
            except (OSError, URLError, TimeoutError):
                pass
        time.sleep(2)
    raise OrchestrationError(f"server did not become healthy within {timeout:g}s; see {log_path}")


def _run_inside_container(manifest: dict[str, Any], server_url: str) -> list[Path]:
    repo = Path(manifest["repository_root"])
    results = Path(manifest["results_dir"])
    results.mkdir(parents=True, exist_ok=True)
    experiment_id = str(manifest["experiment_id"])
    sentinel = results / ".benchmark-running"
    memory_output = results / "gpu-memory-%N-%t.log"
    memory_log = results / "gpu-memory-launcher.log"
    client_log = results / "benchmark-client.log"
    help_path = Path(manifest.get("runtime_help_path", results / "vllm-bench-help.txt"))
    plan_path = results / f"{experiment_id}.plan.json"
    config = Path(manifest["config"])
    model = Path(manifest["model_checkpoint"])
    tokenizer = Path(manifest["tokenizer"])
    edf = Path(manifest["container_edf"])
    container_environment = _container_environment(manifest)
    hostname = urlparse(server_url).hostname
    if hostname:
        bypass = container_environment.get("NO_PROXY", container_environment.get("no_proxy", ""))
        bypass = ",".join(filter(None, (bypass, hostname, "localhost", "127.0.0.1")))
        container_environment["NO_PROXY"] = container_environment["no_proxy"] = bypass
    mounts = _container_mounts(manifest, container_environment)
    memory_command = [
        "srun",
        "--overlap",
        "--exact",
        "--nodes=4",
        "--ntasks=4",
        "--ntasks-per-node=1",
        "--cpus-per-task=1",
        "--gpus-per-node=4",
        "--network=disable_rdzv_get",
        f"--environment={edf}",
        f"--container-mounts={mounts}",
        f"--output={memory_output}",
        "bash",
        "-c",
        "while test -e " + shlex_quote(str(sentinel)) + "; do "
        "date --iso-8601=seconds; nvidia-smi --query-gpu=timestamp,index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits; sleep 1; done",
    ]
    memory_process: subprocess.Popen[str] | None = None
    memory_stream = None
    memory_error: str | None = None
    raw_results: list[Path] = []
    if sentinel.exists():
        raise FileExistsError(f"refusing to reuse benchmark sentinel: {sentinel}")
    if client_log.exists() or plan_path.exists():
        raise FileExistsError(f"refusing to overwrite benchmark client artifacts in {results}")
    if memory_log.exists() or list(results.glob("gpu-memory-*-*.log")):
        raise FileExistsError(f"refusing to overwrite GPU memory artifacts in {results}")
    sentinel.touch()
    try:
        memory_stream = memory_log.open("x", encoding="utf-8")
        memory_process = subprocess.Popen(
            memory_command,
            cwd=repo,
            env=container_environment,
            start_new_session=True,
            text=True,
            stdout=memory_stream,
            stderr=subprocess.STDOUT,
        )
        shell = " ".join(
            [
                "set -euo pipefail;",
                "unset VIRTUAL_ENV PYTHONHOME PYTHONPATH;",
                f"cd {shlex_quote(str(repo))};",
                "export CS433_BENCHMARK_APPROVED=1;",
                (
                    "python -m experiments.chonk_quantization.benchmarking.plan run --execute "
                    f"--config {shlex_quote(str(config))} --model chonk "
                    f"--tokenizer {shlex_quote(str(tokenizer))} --checkpoint {shlex_quote(str(model))} "
                    f"--server-url {shlex_quote(server_url)} --experiment-id {shlex_quote(experiment_id)} "
                    f"--output-dir {shlex_quote(str(results))} --runtime-help {shlex_quote(str(help_path))} "
                    f"--plan-output {shlex_quote(str(plan_path))}"
                ),
            ]
        )
        client_command = [
            "srun",
            "--overlap",
            "--exact",
            "--nodes=1",
            "--ntasks=1",
            "--cpus-per-task=4",
            "--gpus-per-task=1",
            "--mem=64G",
            "--network=disable_rdzv_get",
            f"--environment={edf}",
            f"--container-mounts={mounts}",
            "bash",
            "-c",
            shell,
        ]
        with client_log.open("x", encoding="utf-8") as stream:
            completed = subprocess.run(
                client_command,
                cwd=repo,
                env=container_environment,
                check=False,
                text=True,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        if completed.returncode:
            raise subprocess.CalledProcessError(completed.returncode, client_command)
        raw_results = sorted(results.glob(f"{experiment_id}-rep-*.json"))
        expected = int(manifest.get("repetitions", 3))
        if len(raw_results) != expected:
            raise OrchestrationError(
                f"benchmark exited successfully but wrote {len(raw_results)} of {expected} raw JSON files"
            )
        for result_path in raw_results:
            try:
                payload = json.loads(result_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
                raise OrchestrationError(f"raw benchmark result is not valid JSON: {result_path}") from error
            if not isinstance(payload, (dict, list)) or not payload:
                raise OrchestrationError(f"raw benchmark result is empty: {result_path}")
    finally:
        with contextlib.suppress(FileNotFoundError):
            sentinel.unlink()
        if memory_process is not None:
            try:
                memory_process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                _terminate_group(memory_process, timeout=5)
            if memory_process.returncode not in (None, 0):
                memory_error = (
                    f"GPU memory sampler exited with {memory_process.returncode}; see {memory_log}"
                )
        if memory_stream is not None:
            memory_stream.close()
    if memory_error:
        raise OrchestrationError(memory_error)
    memory_outputs = sorted(results.glob("gpu-memory-*-*.log"))
    if len(memory_outputs) < int(manifest.get("nodes", 4)):
        raise OrchestrationError(
            f"GPU memory sampler produced {len(memory_outputs)} per-node logs; "
            f"expected at least {manifest.get('nodes', 4)}"
        )
    return raw_results


def shlex_quote(value: str) -> str:
    """Shell-quote a path for the bash command run inside the container."""
    return shlex.quote(value)


def run_manifest(manifest_path: Path, *, execute: bool) -> int:
    env = validate_execution_authorization(execute=execute)
    manifest = _read_manifest(manifest_path)
    repo = _absolute_existing(str(manifest["repository_root"]), label="repository root", directory=True)
    server_script = _absolute_existing(str(manifest["server_script"]), label="server child script", directory=False)
    results = _absolute_output(str(manifest["results_dir"]), label="results directory")
    config_path = _absolute_existing(str(manifest["config"]), label="benchmark config", directory=False)
    edf_path = _absolute_existing(str(manifest["container_edf"]), label="container EDF", directory=False)
    if manifest.get("prefix_cache_flag") != _PREFIX_CACHE_FLAG:
        raise OrchestrationError("rendered manifest has no verified prefix-cache disable flag")
    if manifest.get("server_script_sha256") != _sha256(server_script):
        raise OrchestrationError("rendered server child script hash does not match its manifest")
    if manifest.get("config_sha256") != _sha256(config_path):
        raise OrchestrationError("benchmark config hash does not match its manifest")
    if manifest.get("container_edf_sha256") != _sha256(edf_path):
        raise OrchestrationError("container EDF hash does not match its manifest")
    server_log = results / "server-child.log"
    status_path = results / "benchmark-status.json"
    if status_path.exists():
        raise FileExistsError(f"refusing to overwrite status file: {status_path}")
    if server_log.exists():
        raise FileExistsError(f"refusing to overwrite server log: {server_log}")
    server_env = dict(env)
    for key in ("VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH"):
        server_env.pop(key, None)
    if manifest.get("scratch_root"):
        server_env["SCRATCH"] = str(manifest["scratch_root"])
    if manifest.get("home"):
        server_env["HOME"] = str(manifest["home"])
    server_process: subprocess.Popen[str] | None = None
    status: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": manifest["experiment_id"],
        "status": "running",
        "model_checkpoint": manifest["model_checkpoint"],
        "quantization_format": manifest["quantization_format"],
        "training_token_count_status": manifest.get("training_token_count_status", "unverified"),
        "slurm_job_id": env.get("SLURM_JOB_ID"),
        "source_git_commit": manifest.get("source_git_commit"),
        "config_sha256": manifest.get("config_sha256"),
        "container_edf_sha256": manifest.get("container_edf_sha256"),
    }
    try:
        help_path, server_help_path = _probe_runtime(manifest, _container_environment(manifest))
        status["runtime_help_sha256"] = _sha256(help_path)
        status["server_help_sha256"] = _sha256(server_help_path)
        with server_log.open("x", encoding="utf-8") as stream:
            server_process = subprocess.Popen(
                ["bash", str(server_script)],
                cwd=repo,
                env=server_env,
                start_new_session=True,
                stdout=stream,
                stderr=subprocess.STDOUT,
                text=True,
            )
        server_url = _wait_for_health(server_process, server_log, timeout=1800)
        status["server_url"] = server_url
        raw_results = _run_inside_container(manifest, server_url)
        status["status"] = "completed"
        status["measurement_status"] = "raw_json_written"
        status["raw_result_files"] = [str(path) for path in raw_results]
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        return 0
    except BaseException as error:
        status["status"] = "failed"
        status["error"] = f"{type(error).__name__}: {error}"
        with contextlib.suppress(OSError):
            if not status_path.exists():
                status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        raise
    finally:
        _terminate_group(server_process)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    render = sub.add_parser("render", help="render scripts without submitting")
    render.add_argument("--experiment-id", required=True)
    render.add_argument("--model", required=True)
    render.add_argument("--checkpoint", required=True)
    render.add_argument("--tokenizer", required=True)
    render.add_argument("--container-edf", required=True)
    render.add_argument("--repo-root", required=True)
    render.add_argument("--scratch-root", required=True)
    render.add_argument("--output-dir", required=True)
    render.add_argument("--results-dir", required=True)
    render.add_argument("--config", default="experiments/chonk_quantization/configs/hf_bf16_control.yaml")
    render.add_argument("--account", required=True)
    render.add_argument("--partition", required=True)
    render.add_argument("--host-python", required=True)
    render.add_argument("--reservation", default="")
    run = sub.add_parser("run", help="run a rendered manifest inside a Slurm allocation")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--execute", action="store_true")
    probe = sub.add_parser("probe-runtime", help="inspect container CLI only inside a Slurm allocation")
    probe.add_argument("--manifest", type=Path, required=True)
    probe.add_argument("--execute", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "render":
            inputs = RenderInputs(
                experiment_id=args.experiment_id,
                model=_absolute_existing(args.model, label="model checkpoint directory", directory=True),
                checkpoint=_absolute_existing(args.checkpoint, label="selected checkpoint path", directory=True),
                tokenizer=_absolute_existing(args.tokenizer, label="tokenizer path"),
                container_edf=_absolute_existing(args.container_edf, label="container EDF", directory=False),
                repo_root=_absolute_existing(args.repo_root, label="repository root", directory=True),
                scratch_root=_absolute_existing(args.scratch_root, label="scratch root", directory=True),
                output_dir=_absolute_output(args.output_dir, label="output directory"),
                results_dir=_absolute_output(args.results_dir, label="results directory"),
                config=_absolute_existing(args.config, label="benchmark config", directory=False),
                account=args.account,
                partition=args.partition,
                host_python=args.host_python,
                reservation=args.reservation,
            )
            artifacts = render_artifacts(inputs)
            for label, path in artifacts.items():
                print(f"Rendered {label}: {path}")
            return 0
        if args.command == "probe-runtime":
            validate_execution_authorization(execute=args.execute)
            manifest = _read_manifest(args.manifest)
            _absolute_output(str(manifest["results_dir"]), label="probe results directory")
            edf = Path(manifest["container_edf"])
            if _sha256(edf) != manifest.get("container_edf_sha256"):
                raise OrchestrationError("container EDF changed after probe preparation")
            paths = _probe_runtime(manifest, _container_environment(manifest))
            print("Runtime probe complete; no model loaded:", *paths)
            return 0
        return run_manifest(args.manifest, execute=args.execute)
    except (BenchmarkPlanError, FileNotFoundError, FileExistsError, PermissionError, OrchestrationError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"benchmark orchestration refused/failed: {error}") from error


if __name__ == "__main__":
    raise SystemExit(main())
