# Inference launchers

`inference/main.py` loads a Python config with `build_inference_config(model, step)` and
renders or submits a Slurm job through Spellbook. It supports Megatron, standard vLLM,
and disaggregated vLLM prefill/decode (PD) servers.

The generic examples are render-tested. Actual loading depends on the model
architecture and selected image; review compatible runtime options and mounts,
including any Ritom cache paths, before starting a GPU run.

## vLLM

The examples serve MoE models from a local Hugging Face directory or a Hugging Face
model ID. They use TP=1, expert parallelism, four GPUs per node, and default to four nodes for
standard serving or two prefill plus two decode nodes for PD.

Render a standard vLLM job:

```bash
uv run python inference/main.py render \
  --config inference/examples/vllm_server.py \
  --model /path/to/huggingface/model
```

Render a disaggregated prefill/decode job:

```bash
uv run python inference/main.py render \
  --config inference/examples/vllm_pd_server.py \
  --model /path/to/huggingface/model
```

Add `submit` in place of `render` to submit the generated job. The generated script path
is printed for `render`. Set `CONTAINER_EDF` to use another container; otherwise the
examples use `inference/vllm-apertus2.toml`. Set `SLURM_ACCOUNT` (default `infra01`),
`SLURM_PARTITION` (default `preemptable`), `SLURM_RESERVATION`, and
`INFERENCE_SLURM_TIME` to adjust the allocation. Standard serving also supports
`VLLM_NODES`; PD supports `VLLM_PREFILL_NODES` and `VLLM_DECODE_NODES`. `SERVED_MODEL_NAME`
sets the API model name. Copy an example to customize parallelism, vLLM arguments, mount
paths, environment variables, or log location.

The PD example uses the generic proxy at
`inference/vendor/vllm/disagg_proxy_multiturn.py` and configures its health endpoint as
`/health`. Ensure the proxy file is present in the checkout before submitting.

## Megatron

Megatron configs use the same interface, but require a checkpoint step:

```bash
uv run python inference/main.py render \
  --config examples/inference.py --model model-name --step 1000
```

## Chonk inference

### Native Megatron checkpoint

From the repo root, select an iteration in `kda_120b_chonk.py`'s checkpoint root:

```bash
SLURM_PARTITION=preemptable SLURM_RESERVATION= \
  uv run python inference/main.py submit --config inference/kda_120b_chonk.py \
  --model kda-120b-moe-256e-latent-kda31-nope-muonmd-lr6.16e-3-mlr3.08e-2-chonk-chonk \
  --step STEP
```

Use `render` instead of `submit` to inspect the Slurm job first. The server URL
is printed in its job log; connect with `uv run python -m tools.inference.client
interactive`. This launcher consumes a native checkpoint, **not** the HF export.

### vLLM from an HF export

`chonk_vllm.py` uses Spellbook's `VLLMServerConfig` launcher: four GH200 nodes,
TP1/DP16/EP16, BF16, AGRS and CUDA graphs. It matches the benchmarked Chonk recipe
in `alps-extended-images` branch `app/vllm-apertus2`,
`Alps-Images/apps/vllm-apertus2/example/chonk/serve.sh`: native NUMA binding,
0.95 GPU utilization, eight sequences and 512 batched tokens per engine, and
RunAI distributed loading with concurrency4 / 16GiB. Chonk has seven KV heads;
TP2 is not supported for this checkpoint. Runtime/kernel caches use node-local
`/tmp`, not HOME.

It uses `inference/vllm-apertus2.toml` by default; set `CONTAINER_EDF` to override it.
Give the server a completed HF export or a published HF checkpoint; it does
not need the native checkpoint. These Chonk HF copies are available on Ritom
and Capstor (choose one path for `--model`):

| Checkpoint | Ritom | Capstor |
| --- | --- | --- |
| Base iter 0059000 | `/ritom/scratch/cscs/anowak/chonk-hf/base-iter-0059000` | `/capstor/store/cscs/swissai/infra01/apertus_checkpoints/v2/hf/chonk/pretraining/base_model/base-iter-0059000` |
| Base iter 0059604 | `/ritom/scratch/cscs/anowak/chonk-hf/base-iter-0059604` | `/capstor/store/cscs/swissai/infra01/apertus_checkpoints/v2/hf/chonk/pretraining/base_model/base-iter-0059604` |
| Long-context iter 0003576 | `/ritom/scratch/cscs/anowak/chonk-hf/long-context-iter-0003576` | `/capstor/store/cscs/swissai/infra01/apertus_checkpoints/v2/hf/chonk/pretraining/long_context/long-context-iter-0003576` |

```bash
uv run --locked python inference/main.py render \
  --config inference/chonk_vllm.py --model /path/to/chonk-hf-export
uv run --locked python inference/main.py submit \
  --config inference/chonk_vllm.py --model /path/to/chonk-hf-export
```

Logs go to `$SCRATCH/tmp/chonk-vllm-server/slurm_logs/chonk-vllm/`.
The log prints `Server URL: http://<node-ip>:8000`. From a login node:

```bash
INFERENCE_SERVER_URL=http://<node-ip>:8000 INFERENCE_MODEL=chonk \
  uv run python -m tools.inference.client completion \
  "What makes a life meaningful? Compare Aristotle's view with existentialism." \
  --temperature 0.7 --top-p 0.9 --max-tokens 64
```

The standard server defaults to 65,536 total input/output tokens, matching the
benchmarked near-64k recipe. Set `VLLM_MAX_MODEL_LEN` to override it. This is
serving capacity, not a claim about model quality beyond trained context.
`SLURM_ACCOUNT`, `SLURM_PARTITION`, `SLURM_RESERVATION`, `INFERENCE_SLURM_TIME`,
`INFERENCE_LOG_DIR` and `VLLM_NODES` override job settings. Choose an available
account/partition; no reservation is selected by default. The direct
`inference/chonk_vllm.py render|submit` CLI remains supported.

For HF conversion, API evaluations, checkpoint watching and prompt samples, see
`evals/README.md` in the lab's `apertus2_experiments` repository. The native Megatron and PD launchers
remain separate and unchanged.

#### Online FP8 for MLPs

BF16 remains the default. Set `FP8=1` to quantize routed experts, shared experts,
and dense MLPs online with 128×128 block FP8 weights. Attention/KDA projections,
routers, latent projections, embeddings, and the output head stay in BF16.
The source HF checkpoint is not changed and needs no FP8 conversion.

```bash
FP8=1 uv run --locked python inference/main.py render \
  --config inference/chonk_vllm.py --model /path/to/chonk-hf-export
FP8=1 uv run --locked python inference/main.py submit \
  --config inference/chonk_vllm.py --model /path/to/chonk-hf-export
```

Unset `FP8` or set `FP8=0` to return to BF16. Invalid values fail before submission.
Stop a standalone server with `scancel JOB_ID`; the evaluation pipeline cleans up
its own server on completion or failure.

### Disaggregated vLLM (prefill/decode)

`chonk_vllm_pd.py` uses Spellbook's `VLLMPDServerConfig`: 2 prefill nodes and
2 decode nodes (EP8 per group), with a routing proxy. Use the same HF path:

```bash
uv run python -m inference.chonk_vllm_pd render --model /path/to/chonk-hf-export
uv run python -m inference.chonk_vllm_pd submit --model /path/to/chonk-hf-export
```

Logs go to `$SCRATCH/tmp/chonk-vllm-pd/slurm_logs/chonk-vllm-pd/`; the job
prints the proxy URL on port 9000. Set `INFERENCE_SERVER_URL` to that URL
and `INFERENCE_MODEL=chonk` for the same client command above. The required
proxy is vendored at `inference/vendor/vllm/disagg_proxy_multiturn.py`. It
matches the image-pinned `andresnowak/vllm@929e3cf` byte-for-byte; its
Apache-2.0 license is alongside it. Spellbook runs it from the mounted repo,
so no separate vLLM source checkout is needed. Normal and PD servers both
passed health and generation on the long-context HF export.
