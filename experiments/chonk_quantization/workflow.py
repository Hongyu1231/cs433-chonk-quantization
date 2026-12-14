"""Validate, plan, and render with upstream launchers. No submission entrypoint."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

from experiments.chonk_quantization.native_eval import (
    ROOT,
    build_eval_config,
    experiment_id,
    required,
)

CONFIGS = Path(__file__).with_name("configs")
MODEL = "kda-120b-moe-256e-latent-kda31-nope-muonmd-lr6.16e-3-mlr3.08e-2-chonk-chonk"
COMMON = (
    "node_count", "gpus_per_node", "batch_size", "sequence_length",
    "evaluation_group", "seed", "warmup_requests", "measured_requests",
    "repetitions", "max_num_batched_tokens", "target_modules", "activation_dtype",
)


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or cfg.get("schema_version") != 1:
        raise ValueError(f"{path}: expected configuration schema_version 1")
    for key in ("experiment", "backend", "status", "quantization_format", "comparison_family"):
        if not isinstance(cfg.get(key), str) or not cfg[key]:
            raise ValueError(f"{path}: missing {key}")
    for key in (
        "node_count", "gpus_per_node", "batch_size", "sequence_length",
        "warmup_requests", "measured_requests", "repetitions",
    ):
        if type(cfg.get(key)) is not int or cfg[key] <= 0:
            raise ValueError(f"{path}: {key} must be a positive integer")
    if cfg["gpus_per_node"] != 4:
        raise ValueError(f"{path}: upstream Chonk recipes require four GPUs per node")
    return cfg


def validate_configs() -> None:
    configs = {path.stem: load_config(path) for path in sorted(CONFIGS.glob("*.yaml"))}
    control = configs["hf_bf16_control"]
    for name in ("int8", "int4"):
        for key in COMMON:
            if configs[name].get(key) != control.get(key):
                raise ValueError(f"{name}.{key} differs from the HF BF16 control")
    for name, cfg in configs.items():
        print(f"{name}: {cfg['status']} ({cfg['node_count'] * cfg['gpus_per_node']} GPUs)")


def render(cfg: dict, step: int | None) -> str:
    # These are the only implemented formats; editing a candidate's status cannot
    # accidentally dispatch an integer run through an unquantized launcher.
    if cfg["experiment"] not in {"baseline", "hf_bf16_control"}:
        raise ValueError(cfg.get("blocker", "No validated integer adapter exists"))
    required("SLURM_ACCOUNT")
    required("SLURM_PARTITION")
    required("SCRATCH")
    artifact = Path(required("CHONK_RESULTS_DIR")) / experiment_id()
    if cfg["backend"] == "megatron":
        if step is None or step <= 0:
            raise ValueError("Native rendering requires --step with the confirmed checkpoint iteration")
        # Spellbook 0.3.1 has no public native render API. This pinned pure
        # renderer is covered by our adapter test; it never calls sbatch.
        from evals.megatron_eval import _render

        native = build_eval_config(MODEL, cfg["evaluation_group"])
        if (native.nodes, native.gpus_per_node, native.batch_size, native.seq_length) != (
            cfg["node_count"], cfg["gpus_per_node"], cfg["batch_size"], cfg["sequence_length"],
        ):
            raise ValueError("Native workload differs from upstream recipe; review before changing it")
        return _render(native, step, dependency_singleton=False)
    from tools.inference.vllm_server import render as render_server

    from inference.chonk_vllm import build_config

    if cfg["quantization_format"] != "bf16" or cfg["backend"] != "vllm":
        raise ValueError("Only the existing BF16 HF control is implemented")
    if os.environ.get("FP8", "0") != "0":
        raise ValueError("Unset FP8 or set FP8=0 for the HF BF16 control")
    required("CONTAINER_EDF")
    server = build_config(required("CHONK_HF_CHECKPOINT"), cfg["sequence_length"])
    server.name = experiment_id()
    server.nodes = cfg["node_count"]
    server.log_dir = str(artifact / "server-logs")
    server.vllm_args.update(
        max_num_seqs=cfg["batch_size"],
        max_num_batched_tokens=cfg["max_num_batched_tokens"],
        seed=cfg["seed"],
    )
    return render_server(server)


def main() -> None:
    load_dotenv(ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("validate", "plan", "render"))
    parser.add_argument("--config", type=Path, default=CONFIGS / "baseline.yaml")
    parser.add_argument("--step", type=int)
    parser.add_argument("--output-dir", type=Path, default=ROOT / ".deps/chonk-rendered")
    args = parser.parse_args()
    try:
        validate_configs()
        if args.command == "validate":
            return
        cfg = load_config(args.config)
        if args.command == "plan":
            print(json.dumps(cfg, indent=2))
            print("No jobs submitted. Render requires explicit allocation/checkpoint environment values.")
            return
        if os.name != "posix":
            raise ValueError(
                "Render on Clariden/Linux: upstream launchers resolve host paths. "
                "Windows supports validate and plan."
            )
        script = render(cfg, args.step)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        path = args.output_dir / f"{experiment_id()}.sbatch"
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(script)
        print(f"Rendered only: {path}. Review it before submitting.")
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
