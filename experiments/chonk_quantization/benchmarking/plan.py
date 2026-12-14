"""Build and, behind an explicit safety switch, run a vLLM serving benchmark.

This module does not start a server or submit Slurm work.  ``run`` executes the
already-rendered benchmark client inside an existing Slurm allocation only.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import shlex
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml


class BenchmarkPlanError(ValueError):
    """The requested benchmark cannot be represented safely by this runtime."""


_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
_REQUIRED_FLAGS = (
    "--backend",
    "--base-url",
    "--endpoint",
    "--model",
    "--tokenizer",
    "--dataset-name",
    "--random-input-len",
    "--random-output-len",
    "--num-prompts",
    "--request-rate",
    "--max-concurrency",
    "--num-warmups",
    "--seed",
    "--save-result",
    "--result-dir",
    "--result-filename",
    "--percentile-metrics",
    "--metric-percentiles",
    "--trust-remote-code",
    "--metadata",
    "--ignore-eos",
    "--random-range-ratio",
)


@dataclasses.dataclass(frozen=True)
class BenchmarkSpec:
    """A fully specified, comparable serving workload.

    ``num_prompts`` is the measured request count; ``num_warmups`` is passed to
    vLLM's unmeasured warmup option.  One command is emitted per repetition so
    each raw JSON result is independently auditable.
    """

    experiment_id: str
    model: str
    tokenizer: str
    server_url: str
    checkpoint: str
    output_dir: str
    quantization_format: str
    target_modules: str
    sequence_length: int = 4096
    output_length: int = 128
    num_prompts: int = 128
    num_warmups: int = 16
    max_concurrency: int = 8
    repetitions: int = 3
    seed: int = 1234
    endpoint: str = "/v1/completions"
    config_sha256: str = ""

    def __post_init__(self) -> None:
        for name in ("experiment_id",):
            value = getattr(self, name)
            if not _IDENTIFIER.fullmatch(value):
                raise BenchmarkPlanError(
                    f"{name} must match {_IDENTIFIER.pattern}: {value!r}"
                )
        if not self.model or not self.tokenizer or not self.checkpoint:
            raise BenchmarkPlanError("model, tokenizer, and checkpoint are required")
        if not re.fullmatch(r"[0-9a-f]{64}", self.config_sha256):
            raise BenchmarkPlanError("config_sha256 must be a 64-character lowercase SHA256")
        parsed = urlparse(self.server_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise BenchmarkPlanError("server_url must be an http(s) URL")
        if not self.endpoint.startswith("/"):
            raise BenchmarkPlanError("endpoint must start with '/'")
        for name in (
            "sequence_length",
            "output_length",
            "num_prompts",
            "num_warmups",
            "max_concurrency",
            "repetitions",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise BenchmarkPlanError(f"{name} must be a positive integer")
        if self.output_length >= self.sequence_length:
            raise BenchmarkPlanError("output_length must be smaller than sequence_length")

    @property
    def input_length(self) -> int:
        return self.sequence_length - self.output_length


def load_runtime_help(path: str | Path) -> str:
    """Read a captured ``vllm bench serve --help=all`` transcript."""
    help_path = Path(path)
    if not help_path.is_file():
        raise FileNotFoundError(help_path)
    text = help_path.read_text(encoding="utf-8")
    if not text.strip():
        raise BenchmarkPlanError(f"runtime help is empty: {help_path}")
    return text


def validate_runtime_help(help_text: str, required: Sequence[str] = _REQUIRED_FLAGS) -> None:
    """Reject a command unless the selected runtime advertises every flag."""
    # Do not use substring matching here: ``--seed-other`` must not satisfy a
    # requirement for ``--seed``.  vLLM help renders flags followed by a space,
    # punctuation, or an ``=`` metavar, so extracting option tokens keeps the
    # compatibility gate independent of help formatting.
    advertised = set(re.findall(r"(?<![A-Za-z0-9_-])--[A-Za-z0-9][A-Za-z0-9_-]*", help_text))
    missing = [flag for flag in required if flag not in advertised]
    if missing:
        raise BenchmarkPlanError(
            "selected vLLM runtime does not advertise required benchmark flags: "
            + ", ".join(missing)
        )


def _safe_metadata(value: str) -> str:
    if not value or any(char.isspace() for char in value) or "=" in value:
        raise BenchmarkPlanError(
            "metadata values must be nonempty single tokens without whitespace or '='"
        )
    return value


def _command(spec: BenchmarkSpec, help_text: str, repetition: int) -> list[str]:
    validate_runtime_help(help_text)
    result_name = f"{spec.experiment_id}-rep-{repetition:02d}.json"
    metadata = [
        f"experiment_id={_safe_metadata(spec.experiment_id)}",
        f"quantization_format={_safe_metadata(spec.quantization_format)}",
        f"target_modules={_safe_metadata(spec.target_modules)}",
        f"repetition={repetition}",
    ]
    return [
        "vllm",
        "bench",
        "serve",
        "--backend",
        "openai",
        "--base-url",
        spec.server_url.rstrip("/"),
        "--endpoint",
        spec.endpoint,
        "--model",
        spec.model,
        "--tokenizer",
        spec.tokenizer,
        "--trust-remote-code",
        "--dataset-name",
        "random",
        "--random-input-len",
        str(spec.input_length),
        "--random-output-len",
        str(spec.output_length),
        "--random-range-ratio",
        "0.0",
        "--ignore-eos",
        "--num-prompts",
        str(spec.num_prompts),
        "--num-warmups",
        str(spec.num_warmups),
        "--request-rate",
        "inf",
        "--max-concurrency",
        str(spec.max_concurrency),
        "--seed",
        str(spec.seed),
        "--percentile-metrics",
        "ttft,itl,e2el",
        "--metric-percentiles",
        "50,95,99",
        "--save-result",
        "--result-dir",
        spec.output_dir,
        "--result-filename",
        result_name,
        "--metadata",
        *metadata,
    ]


def build_plan(spec: BenchmarkSpec, help_text: str) -> dict[str, Any]:
    """Return a JSON-serializable plan without creating output or running work."""
    validate_runtime_help(help_text)
    commands = [_command(spec, help_text, repetition) for repetition in range(1, spec.repetitions + 1)]
    return {
        "schema_version": 1,
        "status": "planned",
        "experiment_id": spec.experiment_id,
        "model": spec.model,
        "tokenizer": spec.tokenizer,
        "model_checkpoint": spec.checkpoint,
        "server_url": spec.server_url,
        "endpoint": spec.endpoint,
        "quantization_format": spec.quantization_format,
        "target_modules": spec.target_modules,
        "sequence_length": spec.sequence_length,
        "input_length": spec.input_length,
        "output_length": spec.output_length,
        "num_prompts": spec.num_prompts,
        "num_warmups": spec.num_warmups,
        "max_concurrency": spec.max_concurrency,
        "repetitions": spec.repetitions,
        "seed": spec.seed,
        "config_sha256": spec.config_sha256,
        "runtime_help_sha256": hashlib.sha256(help_text.encode()).hexdigest(),
        "runtime_help_source": "vllm bench serve --help=all",
        "benchmark_command": commands,
        "measurement_status": "unmeasured",
        "notes": [
            "Commands target an already-running server; they do not start or submit one.",
            "Run one repetition per result file and retain raw JSON plus stdout/stderr.",
            "No throughput, latency, memory, or quality value is inferred here.",
        ],
    }


def write_plan(plan: dict[str, Any], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    destination.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")


def validate_execution_authorization(
    *, execute: bool, environment: dict[str, str] | None = None
) -> dict[str, str]:
    """Check execution gates before creating a plan or result directory."""
    if not execute:
        raise PermissionError("run requires --execute")
    env = dict(os.environ if environment is None else environment)
    if env.get("CS433_BENCHMARK_APPROVED") != "1":
        raise PermissionError("set CS433_BENCHMARK_APPROVED=1 to confirm this GPU run")
    if not env.get("SLURM_JOB_ID"):
        raise PermissionError("benchmark execution requires an existing SLURM_JOB_ID")
    return env


def _validate_result_artifact(path: Path) -> None:
    if not path.is_file():
        raise BenchmarkPlanError(f"vLLM exited successfully but wrote no result JSON: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise BenchmarkPlanError(f"vLLM result is not valid JSON: {path}") from error
    if not isinstance(payload, (dict, list)) or not payload:
        raise BenchmarkPlanError(f"vLLM result JSON is empty: {path}")


def execute_plan(
    plan: dict[str, Any],
    *,
    execute: bool = False,
    environment: dict[str, str] | None = None,
    command_name: str = "vllm",
) -> list[int]:
    """Run commands only inside an existing Slurm allocation.

    This never invokes ``sbatch`` or ``srun``.  ``execute=True`` is an explicit
    programmatic opt-in; the environment gate is intentionally separate so a
    copied plan cannot accidentally run in a login shell.
    """
    env = validate_execution_authorization(execute=execute, environment=environment)
    commands = plan.get("benchmark_command")
    if not isinstance(commands, list) or not commands:
        raise BenchmarkPlanError("plan has no benchmark commands")
    output_dir = Path(str(plan["output_dir"])) if "output_dir" in plan else None
    if output_dir is None:
        # Older plans do not have this redundant field; derive it from commands.
        output_dir = Path(str(commands[0][commands[0].index("--result-dir") + 1]))
    output_dir.mkdir(parents=True, exist_ok=True)
    exit_codes: list[int] = []
    for index, command in enumerate(commands, start=1):
        if not isinstance(command, list) or not command:
            raise BenchmarkPlanError(f"invalid command at repetition {index}")
        command = list(command)
        if command[0] == "vllm" and command_name != "vllm":
            command[0] = command_name
        result_name = command[command.index("--result-filename") + 1]
        result_path = output_dir / result_name
        log_path = output_dir / f"{Path(result_name).stem}.log"
        if result_path.exists() or log_path.exists():
            raise FileExistsError(f"refusing to overwrite benchmark artifact: {result_path}")
        completed = subprocess.run(
            command,
            check=False,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        log_path.write_text(completed.stdout, encoding="utf-8")
        exit_codes.append(completed.returncode)
        if completed.returncode:
            break
        _validate_result_artifact(result_path)
    return exit_codes


def _read_config(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise BenchmarkPlanError(f"config must contain a mapping: {path}")
    return value


def _spec_from_args(args: argparse.Namespace) -> BenchmarkSpec:
    config_path = Path(args.config)
    config = _read_config(config_path)
    config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
    experiment_id = args.experiment_id or str(config.get("experiment", ""))
    return BenchmarkSpec(
        experiment_id=experiment_id,
        model=args.model,
        tokenizer=args.tokenizer,
        server_url=args.server_url,
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        quantization_format=args.quantization_format or str(config.get("quantization_format", "")),
        target_modules=args.target_modules or str(config.get("target_modules", "")),
        sequence_length=args.sequence_length or int(config.get("sequence_length", 4096)),
        output_length=args.output_length,
        num_prompts=args.num_prompts or int(config.get("measured_requests", 128)),
        num_warmups=args.num_warmups or int(config.get("warmup_requests", 16)),
        max_concurrency=args.max_concurrency or int(config.get("batch_size", 8)),
        repetitions=args.repetitions or int(config.get("repetitions", 3)),
        seed=args.seed if args.seed is not None else int(config.get("seed", 1234)),
        config_sha256=config_sha256,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    probe = sub.add_parser("probe", help="capture vllm bench serve --help=all only")
    probe.add_argument("--output", type=Path, required=True)
    probe.add_argument("--vllm-command", default="vllm")
    for command in ("plan", "run"):
        child = sub.add_parser(command)
        child.add_argument("--config", default="experiments/chonk_quantization/configs/hf_bf16_control.yaml")
        child.add_argument("--model", default="chonk")
        child.add_argument("--tokenizer", required=True)
        child.add_argument("--checkpoint", required=True)
        child.add_argument("--server-url", required=True)
        child.add_argument("--output-dir", required=True)
        child.add_argument("--runtime-help", type=Path, required=True)
        child.add_argument("--plan-output", type=Path, required=True)
        child.add_argument("--experiment-id")
        child.add_argument("--quantization-format")
        child.add_argument("--target-modules")
        child.add_argument("--sequence-length", type=int)
        child.add_argument("--output-length", type=int, default=128)
        child.add_argument("--num-prompts", type=int)
        child.add_argument("--num-warmups", type=int)
        child.add_argument("--max-concurrency", type=int)
        child.add_argument("--repetitions", type=int)
        child.add_argument("--seed", type=int)
        child.add_argument("--vllm-command", default="vllm")
    sub.choices["run"].add_argument("--execute", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "probe":
        completed = subprocess.run(
            [*shlex.split(args.vllm_command), "bench", "serve", "--help=all"],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if completed.returncode:
            raise SystemExit(completed.returncode)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(completed.stdout, encoding="utf-8")
        return 0
    try:
        if args.command == "run":
            # Refuse before writing a plan or creating the result directory.
            execution_environment = validate_execution_authorization(execute=args.execute)
        spec = _spec_from_args(args)
        help_text = load_runtime_help(args.runtime_help)
        plan = build_plan(spec, help_text)
        # Keep the explicit output directory in the plan for execute_plan.
        plan["output_dir"] = spec.output_dir
        write_plan(plan, args.plan_output)
        print(f"Wrote non-submitting benchmark plan: {args.plan_output}")
        if args.command == "run":
            codes = execute_plan(
                plan,
                execute=True,
                environment=execution_environment,
                command_name=args.vllm_command,
            )
            print(f"Benchmark repetition exit codes: {codes}")
            return 0 if all(code == 0 for code in codes) else 1
        return 0
    except (BenchmarkPlanError, FileNotFoundError, FileExistsError, PermissionError) as error:
        raise SystemExit(f"benchmark setup refused: {error}") from error


if __name__ == "__main__":
    raise SystemExit(main())
