"""Chonk AGRS serving through Spellbook's vLLM launcher."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from tools.inference.vllm_server import VLLMServerConfig, render, submit


def build_config(model: str, max_model_len: int = 65536) -> VLLMServerConfig:
    scratch = Path(os.environ.get("SCRATCH", "/tmp"))
    fp8 = os.environ.get("FP8", "0")
    if fp8 not in {"0", "1"}:
        raise ValueError("FP8 must be 0 or 1")
    fp8 = fp8 == "1"
    container_edf = Path(
        os.environ.get("CONTAINER_EDF", Path(__file__).with_name("vllm-apertus2.toml"))
    )
    if not container_edf.is_file():
        raise FileNotFoundError(
            f"Set CONTAINER_EDF to an existing vLLM EDF: {container_edf}"
        )
    return VLLMServerConfig(
        name="chonk-vllm-fp8-online-mlp" if fp8 else "chonk-vllm",
        model=model,
        served_model_name=os.environ.get("SERVED_MODEL_NAME", "chonk"),
        nodes=int(os.environ.get("VLLM_NODES", "4")),
        gpus_per_node=4,
        tensor_parallel_size=1,
        enable_expert_parallel=True,
        external_data_parallel=False,
        all2all_backend="allgather_reducescatter",
        memory=os.environ.get("VLLM_MEMORY", "800G"),
        account=os.environ.get("SLURM_ACCOUNT", "infra01"),
        partition=os.environ.get("SLURM_PARTITION", "preemptable"),
        reservation=os.environ.get("SLURM_RESERVATION", ""),
        run_time=os.environ.get("INFERENCE_SLURM_TIME", "05:00:00"),
        log_dir=os.environ.get(
            "INFERENCE_LOG_DIR", str(scratch / "tmp/chonk-vllm-server/slurm_logs")
        ),
        container_edf=str(container_edf),
        container_mounts=os.environ.get(
            "CONTAINER_MOUNTS",
            "${SCRATCH}:${SCRATCH},${HOME}:${HOME},"
            "/capstor:/capstor,/iopsstor:/iopsstor,/ritom:/ritom",
        ),
        srun_extra_args="--network=disable_rdzv_get",
        env_vars={
            "VLLM_MAX_STOP_STRINGS": os.environ.get("VLLM_MAX_STOP_STRINGS", "10"),
            "TORCH_EXTENSIONS_DIR": "$XDG_CACHE_HOME/extensions",
            "PYTHONPYCACHEPREFIX": "$XDG_CACHE_HOME/pycache",
            "VLLM_NO_USAGE_STATS": "1",
            "DO_NOT_TRACK": "1",
        },
        vllm_args={
            "dtype": "bfloat16",
            "trust_remote_code": True,
            "load_format": "runai_streamer",
            "model_loader_extra_config": json.dumps(
                {"distributed": not fp8, "concurrency": 4, "memory_limit": 16 * 1024**3}
            ),
            # Serving capacity only; this does not change the checkpoint's trained context.
            "hf_overrides": json.dumps({"max_position_embeddings": max_model_len}),
            "max_model_len": max_model_len,
            "gpu_memory_utilization": float(
                os.environ.get("VLLM_GPU_MEMORY_UTILIZATION", "0.95")
            ),
            "numa_bind": True,
            "moe_backend": "triton",
            "max_num_seqs": 8,
            "max_num_batched_tokens": 512,
            **(
                {
                    "quantization": "online",
                    "quantization_config": json.dumps(
                        {
                            "moe": {"weight": "fp8_per_block_static"},
                            "linear": {"weight": "fp8_per_block_static"},
                            # Quantize MLPs only; keep attention, routers, and latent projections.
                            "ignore": [
                                r"re:^(?!.*\.mlp\.(?:experts(?:\.|$)|"
                                r"(?:shared_experts\.)?(?:gate_up_proj|gate_proj|up_proj|down_proj)"
                                r"(?:\.|$))).*"
                            ],
                        }
                    ),
                }
                if fp8
                else {}
            ),
        },
    )


def build_inference_config(model: str, step: int | None = None) -> VLLMServerConfig:
    del step
    return build_config(model, int(os.environ.get("VLLM_MAX_MODEL_LEN", "65536")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("render", "submit"))
    parser.add_argument(
        "--model", required=True, help="Completed local Chonk HF export"
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=int(os.environ.get("VLLM_MAX_MODEL_LEN", "65536")),
    )
    args = parser.parse_args()
    config = build_config(args.model, args.max_model_len)
    if args.command == "render":
        print(render(config), end="")
    else:
        submit(config)


if __name__ == "__main__":
    main()
