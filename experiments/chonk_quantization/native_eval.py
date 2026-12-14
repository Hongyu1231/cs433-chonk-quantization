"""Apply student allocation/storage overrides to the upstream native evaluator."""

from __future__ import annotations

import importlib.util
import os
import re
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
watch_checkpoint_dir = os.environ.get("CHONK_NATIVE_ROOT", "")


def required(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value or any(marker in value.upper() for marker in ("REPLACE_", "<", ">")):
        raise ValueError(f"Set {name} explicitly; see .env.example and Clariden guide")
    if "\n" in value or "\r" in value:
        raise ValueError(f"{name} must be a single line")
    return value


def experiment_id() -> str:
    value = required("CHONK_EXPERIMENT_ID")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", value):
        raise ValueError("CHONK_EXPERIMENT_ID must be a short letters/digits/_.- identifier")
    return value


def build_eval_config(model: str, group: str = "english"):
    """Keep model flags/tasks/pins; replace upstream personal allocation defaults."""
    source = ROOT / "evals/kda_120b_chonk.py"
    spec = importlib.util.spec_from_file_location("_chonk_native_upstream", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {source}")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(source.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.path[0]
    module.__dict__.update(
        CHECKPOINT_ROOT=Path(required("CHONK_NATIVE_ROOT")),
        MEGATRON_PATH=required("CHONK_MEGATRON_ROOT"),
        ARTIFACT_ROOT=Path(required("CHONK_RESULTS_DIR")) / experiment_id(),
    )
    cfg = module.build_eval_config(model, group)
    cache = Path(required("CHONK_CACHE_ROOT"))
    cfg.account = required("SLURM_ACCOUNT")
    cfg.partition = required("SLURM_PARTITION")
    cfg.reservation = os.environ.get("SLURM_RESERVATION", "")
    cfg.exclude = ""
    cfg.container_edf = required("CHONK_NATIVE_EDF")
    cfg.hf_home = str(cache / "huggingface")
    cfg.wandb_project = os.environ.get("WANDB_PROJECT", "")
    cfg.wandb_id = experiment_id()
    cfg.env_vars.update(
        WANDB_ENTITY=os.environ.get("WANDB_ENTITY", ""),
        WANDB_RUN_GROUP=experiment_id(),
    )
    cfg.eval_runs = [
        replace(run, wandb_id=f"{experiment_id()}-{run.name}") for run in cfg.eval_runs
    ]
    return cfg
