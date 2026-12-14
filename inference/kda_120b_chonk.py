"""Interactive server for the 120B KDA Chonk checkpoint family."""

from __future__ import annotations

import os
from pathlib import Path

from tools.inference.megatron_server import MegatronServerConfig

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = (
    "kda-120b-moe-256e-latent-kda31-nope-muonmd-lr6.16e-3-"
    "mlr3.08e-2-chonk-chonk"
)
CHECKPOINT_ROOT = Path(
    "/iopsstor/scratch/cscs/ahuang/megatron-apertus-moe/"
    "_research/results/ckpts/scaling-ladder"
)
MEGATRON_PATH = os.environ.get(
    "MEGATRON_PATH", "/users/anowak/open_source/Megatron-LM-MoE"
)
MEGATRON_COMMIT = "5129086ee82fac046d60e1ab2e20ebe047477319"
TOKENIZER = str(ROOT / "evals/apertus-mul-200k-tokenizer")


def build_inference_config(model_name: str, ckpt_step: int) -> MegatronServerConfig:
    """Build an eager Spellbook server with standard GPU-resident experts."""
    if model_name != MODEL_NAME:
        raise ValueError(f"Unknown model: {model_name}")

    scratch = Path(os.environ.get("SCRATCH", "/tmp"))
    artifact_root = Path(
        os.environ.get(
            "KDA_120B_INFERENCE_ARTIFACT_ROOT",
            scratch / "tmp/kda-120b-chonk-inference",
        )
    )
    fla_dir = scratch / "tmp/kda-120b-chonk-evals/fla-0.5.2"
    return MegatronServerConfig(
        name=f"kda-120b-chonk-step-{ckpt_step}",
        checkpoint=str(CHECKPOINT_ROOT / model_name),
        ckpt_step=ckpt_step,
        tokenizer_model=TOKENIZER,
        megatron_path=MEGATRON_PATH,
        megatron_commit=MEGATRON_COMMIT,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        expert_parallel_size=8,
        nodes=2,
        gpus_per_node=4,
        seq_length=4096,
        micro_batch_size=8,
        max_requests=8,
        max_tokens=32768,
        cuda_graphs=False,
        pad_moe_experts_for_cuda_graphs=False,
        megatron_args={
            "no_use_tokenizer_model_from_checkpoint_args": True,
            "moe_router_dtype": "fp32",
            "moe_token_dispatcher_type": "alltoall",
            "moe_permute_fusion": True,
            "expert_tensor_parallel_size": 1,
            "attention_output_gate": True,
            "sssglu": True,
            "sandwich_norm": True,
            "scale_embeddings_by_sqrt_hidden": True,
            "experimental_attention_variant": "kda",
            "linear_attention_freq": "([1,1,1,0]*10+[1,0])",
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 28,
            "linear_num_value_heads": 28,
            "linear_attention_safe_output_gate": True,
            "no_rope_freq": 1,
            "moe_router_quantile_balancing_method": "histogram",
            "distributed_timeout_minutes": 180,
        },
        account=os.environ.get("SLURM_ACCOUNT", "infra01"),
        partition=os.environ.get("SLURM_PARTITION", "normal"),
        reservation=os.environ.get(
            "SLURM_RESERVATION", "SD-69241-apertus-1-5-0"
        ),
        run_time=os.environ.get("INFERENCE_SLURM_TIME", "05:00:00"),
        log_dir=str(artifact_root / "slurm_logs"),
        container_edf=os.environ.get(
            "CONTAINER_EDF",
            "/capstor/store/cscs/swissai/infra01/users/gfu/img/"
            "alps-pytorch2512-a139.toml",
        ),
        container_mounts=(
            "${SCRATCH}:${SCRATCH},${HOME}:${HOME},"
            "/capstor:/capstor,/iopsstor:/iopsstor"
        ),
        srun_extra_args="--network=disable_rdzv_get",
        install_commands=(
            "python -m pip install quart hypercorn\n"
            f'mkdir -p "{fla_dir}"\n'
            f'( flock -x 9; if [[ ! -f "{fla_dir}/fla/__init__.py" ]]; then '
            f'python -m pip install --quiet --no-deps --ignore-installed '
            f'--target="{fla_dir}" "flash-linear-attention==0.5.2" '
            '"fla-core==0.5.2"; fi ) '
            f'9>"{fla_dir}.lock"'
        ),
        env_vars={
            "PYTHONPATH": f"{fla_dir}:${{PYTHONPATH}}",
            "KDA_USE_GATE_IN_KERNEL": "1",
            "KDA_FUSED_GATE": "1",
            "KDA_QK_L2NORM_IN_KERNEL": "1",
            "KDA_CONV1D_CUDA": "0",
            "KDA_FUSED_LOW_RANK_GATHER": "1",
        },
    )
