"""Example multi-node vLLM serving config for a Hugging Face model."""

from __future__ import annotations

import os
import re
from pathlib import Path

from tools.inference.vllm_server import VLLMServerConfig

INFERENCE_DIR = Path(__file__).resolve().parents[1]


def build_inference_config(model: str, step: int | None = None) -> VLLMServerConfig:
    """Build a TP=1, EP-enabled server; ``model`` may be a local path or HF ID."""
    del step
    scratch = Path(os.environ.get("SCRATCH", "/tmp"))
    model_name = Path(model.rstrip("/")).name
    model_label = re.sub(r"[^A-Za-z0-9_.-]+", "-", model_name).strip("-.")
    return VLLMServerConfig(
        name=f"vllm-{model_label or 'model'}",
        model=model,
        served_model_name=os.environ.get("SERVED_MODEL_NAME", "model"),
        tensor_parallel_size=1,
        enable_expert_parallel=True,
        nodes=int(os.environ.get("VLLM_NODES", "4")),
        gpus_per_node=4,
        account=os.environ.get("SLURM_ACCOUNT", "infra01"),
        partition=os.environ.get("SLURM_PARTITION", "preemptable"),
        reservation=os.environ.get("SLURM_RESERVATION", ""),
        run_time=os.environ.get("INFERENCE_SLURM_TIME", "05:00:00"),
        log_dir=os.environ.get(
            "INFERENCE_LOG_DIR", str(scratch / "tmp/apertus2-inference/vllm/logs")
        ),
        container_edf=os.environ.get(
            "CONTAINER_EDF", str(INFERENCE_DIR / "vllm-apertus2.toml")
        ),
        container_mounts=os.environ.get(
            "CONTAINER_MOUNTS",
            (
                "${SCRATCH}:${SCRATCH},${HOME}:${HOME},"
                "/capstor:/capstor,/iopsstor:/iopsstor"
            ),
        ),
        srun_extra_args="--network=disable_rdzv_get",
        vllm_args={"dtype": "bfloat16"},
    )
