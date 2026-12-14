"""Evaluate the live 120B KDA Chonk checkpoint family."""

from __future__ import annotations

import os
from pathlib import Path

from definitions import (
    AGIEVAL_LSAT_AR_TASK,
    AGIEVAL_MATH_TASK,
    CONTAINER_EDF,
    EVAL_GROUP_NAMES,
    EVAL_GROUP_PREFETCH,
    EVAL_GROUPS,
    NIAH_GROUPS,
    TOKENIZER,
    ApertusEvalConfig,
)
from evals.megatron_eval import LMEvalRunConfig

MODEL_NAME = (
    "kda-120b-moe-256e-latent-kda31-nope-muonmd-lr6.16e-3-" "mlr3.08e-2-chonk-chonk"
)
CHECKPOINT_ROOTS = (
    Path(
        "/ritom/scratch/cscs/ahuang/megatron-apertus-moe/"
        "_research/results/ckpts/scaling-ladder/chonk"
    ),
    Path(
        "/ritom/scratch/cscs/ahuang/megatron-apertus-moe/"
        "_research/results/ckpts/scaling-ladder"
    )
    / MODEL_NAME,
)
CHECKPOINT_ROOT = next(
    (
        root
        for root in CHECKPOINT_ROOTS
        if (root / "latest_checkpointed_iteration.txt").is_file()
    ),
    CHECKPOINT_ROOTS[0],
)
watch_checkpoint_dir = CHECKPOINT_ROOT
MEGATRON_PATH = os.environ.get(
    "MEGATRON_PATH", "/users/anowak/open_source/Megatron-LM-MoE"
)
# Source model: swiss-ai/pretrain@chonk, commit 45afa1b04c3b1961ab91041a00ab552344d10d75.
# Evaluation code: KDA head merged into canonical checkpoint compatibility.
MEGATRON_COMMIT = "2861186bd504a523257e3a7339b69cd2cc70ff61"
LM_EVAL_COMMIT = "1df38a8349058ea071bc2e2787d5bf37f523e14d"
ARTIFACT_ROOT = Path(
    os.environ.get(
        "KDA_120B_EVAL_ARTIFACT_ROOT",
        "/iopsstor/scratch/cscs/anowak/apertus2/kda-120b-chonk-evals",
    )
)
OPTIONAL_AGIEVAL_GROUP = "agieval"
EXCLUDED_NODES = ("nid007611",)


def _eval_runs(group: str) -> list[LMEvalRunConfig]:
    if group == OPTIONAL_AGIEVAL_GROUP:
        evals = (
            (0, [AGIEVAL_LSAT_AR_TASK, AGIEVAL_MATH_TASK]),
            (3, [AGIEVAL_LSAT_AR_TASK, AGIEVAL_MATH_TASK]),
        )
    elif group in NIAH_GROUPS:
        evals = ((None, ["ruler"]),)
    else:
        evals = EVAL_GROUPS[group]

    runs = []
    for num_fewshot, tasks in evals:
        name = "default" if num_fewshot is None else f"{num_fewshot}shot"
        if group != "english":
            name = f"{group}-{name}"
        runs.append(
            LMEvalRunConfig(
                name=name,
                tasks=list(tasks),
                lm_eval_args=(
                    {} if num_fewshot is None else {"num_fewshot": num_fewshot}
                ),
                env_vars={"DISABLE_MULTIPROC": "1"} if num_fewshot == 0 else {},
                wandb_name=f"kda-120b-chonk-{name}",
                wandb_id=f"kda-120b-chonk-{name}",
            )
        )
    return runs


def build_eval_config(
    model: str = MODEL_NAME,
    group: str = "english",
    use_flex: bool = False,
) -> ApertusEvalConfig:
    if model != MODEL_NAME:
        raise ValueError(f"Unknown model: {model}")
    if group not in {*EVAL_GROUP_NAMES, OPTIONAL_AGIEVAL_GROUP, *NIAH_GROUPS}:
        raise ValueError(f"Unknown evaluation group: {group}")

    dataset_prefetch = (
        {
            AGIEVAL_LSAT_AR_TASK: EVAL_GROUP_PREFETCH["english"][AGIEVAL_LSAT_AR_TASK],
            AGIEVAL_MATH_TASK: EVAL_GROUP_PREFETCH["english"][AGIEVAL_MATH_TASK],
        }
        if group == OPTIONAL_AGIEVAL_GROUP
        else dict(EVAL_GROUP_PREFETCH.get(group, EVAL_GROUP_PREFETCH["english"]))
    )
    if group == "english":
        dataset_prefetch.pop(AGIEVAL_LSAT_AR_TASK, None)
        dataset_prefetch.pop(AGIEVAL_MATH_TASK, None)

    fla_dir = Path(os.environ["SCRATCH"]) / "tmp/kda-120b-chonk-evals/fla-0.5.2"
    lm_eval_extra = "[math]" if group in {"coding", "math", "coding-math"} else ""
    install_commands = (
        f'mkdir -p "{fla_dir}" "${{LM_HARNESS_CACHE_PATH}}"\n'
        f'( flock -x 9; if [[ ! -f "{fla_dir}/fla/__init__.py" ]]; then '
        f'python -m pip install --quiet --no-deps --ignore-installed --target="{fla_dir}" '
        '"flash-linear-attention==0.5.2" "fla-core==0.5.2"; fi ) '
        f'9>"{fla_dir}.lock"\n'
        f'PYTHONPATH="{fla_dir}:${{PYTHONPATH}}" python -c '
        '"import fla; print(fla.__version__)"\n'
        "python -m pip install --no-cache-dir wandb==0.28.0"
    )
    if group in {"coding", "coding-math"}:
        install_commands += (
            '\nif [[ "${SLURM_PROCID}" == "0" ]]; then\n'
            "  python - <<'PYEOF'\n"
            "import evaluate\n"
            'evaluate.load("code_eval")\n'
            "PYEOF\n"
            "fi"
        )

    seq_length = NIAH_GROUPS.get(group, 4096)
    batch_size = 1 if group in NIAH_GROUPS else 8
    log_interval = 1000

    # The merged Megatron revision maps the checkpoint's legacy weight1/weight2
    # schema into standard GPU-resident TEGroupedMLP experts during loading.
    dispatcher_args = (
        "--moe-token-dispatcher-type flex " "--moe-flex-dispatcher-backend deepep "
        if group == "coding-math" and use_flex
        else "--moe-token-dispatcher-type alltoall "
    )
    extra_args = (
        "--no-use-tokenizer-model-from-checkpoint-args "
        "--moe-router-dtype fp32 "
        f"{dispatcher_args}"
        "--moe-permute-fusion "
        "--expert-tensor-parallel-size 1 "
        "--attention-output-gate "
        "--kda-legacy-gate-out-proj-bias "
        "--sssglu "
        "--sandwich-norm "
        "--scale-embeddings-by-sqrt-hidden "
        "--experimental-attention-variant kda "
        "--linear-attention-freq '([1,1,1,0]*10+[1,0])' "
        "--linear-conv-kernel-dim 4 "
        "--linear-key-head-dim 128 "
        "--linear-value-head-dim 128 "
        "--linear-num-key-heads 28 "
        "--linear-num-value-heads 28 "
        "--linear-attention-safe-output-gate "
        "--no-rope-freq 1 "
        "--moe-router-quantile-balancing-method histogram "
        "--distributed-timeout-minutes 180 "
        "--inference-max-seq-length 8192 "
        "--inference-dynamic-batching "
        "--inference-dynamic-batching-block-size 256 "
        # Keep enough active blocks for one full 8192-token sequence. The KDA
        # state makes a 1 GB buffer only 14 blocks (3584 tokens), which can
        # leave longer requests permanently waiting in the MCore scheduler.
        "--inference-dynamic-batching-buffer-size-gb 3 "
        f"--inference-dynamic-batching-max-requests {batch_size} "
        f"--inference-dynamic-batching-max-tokens {batch_size * seq_length} "
        f"--inference-logging-step-interval {log_interval}"
    )
    if group in {"coding", "math", "coding-math"}:
        extra_args += (
            " --cuda-graph-impl local"
            " --inference-dynamic-batching-num-cuda-graphs -1"
            " --moe-pad-experts-for-cuda-graph-inference"
        )
    if group == "paloma" or group in NIAH_GROUPS:
        extra_args += f" --max-position-embeddings {seq_length}"
    if group in NIAH_GROUPS:
        seq_length = NIAH_GROUPS[group]
        extra_args = (
            extra_args.replace(
                "--inference-max-seq-length 8192",
                f"--inference-max-seq-length {seq_length}",
            )
            .replace(
                "--inference-dynamic-batching-max-requests 8",
                "--inference-dynamic-batching-max-requests 1",
            )
            .replace(
                "--inference-dynamic-batching-max-tokens 32768",
                f"--inference-dynamic-batching-max-tokens {seq_length}",
            )
        )
        if seq_length == 16384:
            extra_args = extra_args.replace(
                "--inference-dynamic-batching-buffer-size-gb 3",
                "--inference-dynamic-batching-buffer-size-gb 5",
            )
        lm_eval_extra = "[ruler]"

    dataset_prefetch = (
        {"ruler_essays": ["baber/paul_graham_essays"]}
        if group in NIAH_GROUPS
        else dataset_prefetch
    )

    return ApertusEvalConfig(
        model_name=MODEL_NAME,
        checkpoint_dir=str(CHECKPOINT_ROOT),
        tokenizer_model=TOKENIZER,
        megatron_path=MEGATRON_PATH,
        megatron_commit=MEGATRON_COMMIT,
        eval_runs=_eval_runs(group),
        model_args_extra={
            "load": str(CHECKPOINT_ROOT),
            "use_inference_engine_for_likelihood": True,
        },
        cache_requests="true",
        metadata={
            "tokenizer": TOKENIZER,
            **(
                {"max_seq_lengths": [seq_length]}
                if group == "paloma" or group in NIAH_GROUPS
                else {}
            ),
        },
        batch_size=batch_size,
        devices=64 if group == "paloma" or group in NIAH_GROUPS else 32,
        tp=1,
        ep=8,
        seq_length=seq_length,
        micro_batch_size=batch_size,
        output_dir=str(ARTIFACT_ROOT / "results"),
        log_dir=str(ARTIFACT_ROOT / "slurm_logs"),
        watcher_dir=str(ARTIFACT_ROOT / "watchers"),
        log_samples=False,
        confirm_run_unsafe_code=group in {"coding", "coding-math"},
        extra_args=extra_args,
        account="infra01",
        partition="normal",
        nodes=16 if group == "paloma" or group in NIAH_GROUPS else 8,
        gpus_per_node=4,
        launch_mode="tasks",
        srun_extra_args="--network=disable_rdzv_get",
        run_time="07:00:00",
        reservation="SD-69241-apertus-1-5-0",
        exclude=",".join(EXCLUDED_NODES),
        container_edf=CONTAINER_EDF,
        container_mounts=(
            "${SCRATCH}:${SCRATCH},${HOME}:${HOME},"
            "/capstor:/capstor,/iopsstor:/iopsstor,/ritom:/ritom"
        ),
        wandb_project="apertus-moe-arch-ablations-lc-evals",
        wandb_id="kda-120b-chonk",
        hf_home="/iopsstor/scratch/cscs/anowak/hf_cache",
        dataset_prefetch=dataset_prefetch,
        env_vars={
            "LM_HARNESS_CACHE_PATH": str(ARTIFACT_ROOT / "cache/lm_eval_requests"),
            "PIP_NO_CACHE_DIR": "1",
            "PYTHONPATH": f"{fla_dir}:${{PYTHONPATH}}",
            "KDA_USE_GATE_IN_KERNEL": "1",
            "KDA_FUSED_GATE": "1",
            "KDA_QK_L2NORM_IN_KERNEL": "1",
            "KDA_CONV1D_CUDA": "0",
            "KDA_FUSED_LOW_RANK_GATHER": "1",
            # Stage the EP8/T8192 BF16 Flex/DeepEP tuning for coding-math.
            # The exact latent width 1792 is absent from the catalog, so use
            # the faster of its equidistant 1536 and 2048 proxy shapes.
            **(
                {
                    "UCCL_EP_TRANSPORT": "cxi",
                    "UCCL_EP_DISPATCH_CONFIG": "32,16,512,32,512",
                    "UCCL_EP_COMBINE_CONFIG": "32,4,512,32,512",
                    "UCCL_EP_CPU_TIMEOUT_SECS": "6000",
                }
                if group == "coding-math" and use_flex
                else {}
            ),
            "WANDB_DIR": str(ARTIFACT_ROOT / "wandb"),
            "WANDB_DATA_DIR": str(ARTIFACT_ROOT / "wandb-data"),
            "WANDB_CACHE_DIR": str(ARTIFACT_ROOT / "wandb-cache"),
            "WANDB_ENTITY": "apertus",
            "WANDB_RUN_GROUP": "kda-120b-chonk-evals",
            **(
                {"CODE_EVAL_NUM_WORKERS": "32", "HF_ALLOW_CODE_EVAL": "1"}
                if group in {"coding", "coding-math"}
                else {}
            ),
        },
        lm_eval_install=(
            f'"lm_eval{lm_eval_extra} @ git+https://github.com/andresnowak/'
            f'lm-evaluation-harness@{LM_EVAL_COMMIT}"'
        ),
        lm_eval_install_with_python=True,
        install_commands=install_commands,
    )
