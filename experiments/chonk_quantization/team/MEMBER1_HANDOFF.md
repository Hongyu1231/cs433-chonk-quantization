# Member 1 handoff: INT8 and INT4 Chonk artifacts (2026-12-02)

Historical handoff: these integer artifacts are outside the confirmed 37-variant
FP8/FP4 set. The current handoff is [MEMBER1_GROUPED_HANDOFF.md](MEMBER1_GROUPED_HANDOFF.md).

Member 1's deliverables (D1 feasibility, D2 artifacts) are complete. This page tells
Member 2 and Member 3 what exists, how to use it, and what is still open. Details and
evidence live in [`member_1_quantization/`](../member_1_quantization/README.md).

## 1. What exists

| | INT8 | INT4 |
| --- | --- | --- |
| `artifact_id` | `chonk-base-0059604-w8a16-rtn-channel-v2` | `chonk-base-0059604-w4a16-rtn-g128-v1` |
| Format | W8A16, symmetric RTN, one scale per output channel | W4A16, symmetric RTN, one scale per 128 inputs |
| Tensor bytes (vs BF16 216.5 GB) | 112.5 GB (0.520x) | 61.9 GB (0.286x) |
| Manifest | [manifest](../member_1_quantization/manifests/chonk-base-0059604-w8a16-rtn-channel-v2.json) | [manifest](../member_1_quantization/manifests/chonk-base-0059604-w4a16-rtn-g128-v1.json) |
| Report | [quantization-int8.md](../member_1_quantization/reports/quantization-int8.md) | [quantization-int4.md](../member_1_quantization/reports/quantization-int4.md) |
| Status | `validated` | `validated` |

Weights (HF directory, point vLLM here):

```text
/capstor/store/cscs/swissai/infra01/users/hongyuchen/cs433/chonk_quantization/artifacts/<artifact_id>/weights
```

- **Source:** HF BF16 export `base-iter-0059604`, the same checkpoint as the completed BF16 benchmark (job 3980572).
- **Quantized scope:** MLP weights only (30,078 tensors: routed experts, shared experts, dense MLPs).
- **Unchanged and byte-identical to BF16:** embeddings, `lm_head`, KDA/attention, routers, latent projections, norms.
- **Tokenizer:** identical in all variants; SHA256 `c85903769250eaa7553d83f13a2e2bf96866e76b320a581210d4bfddf820b020`.
- **Calibration data:** none, so there is nothing that could overlap with evaluation data.

**Do not use** `chonk-base-0059604-w8a16-rtn-channel-v1` (scratch only). Its config does not load in the pinned vLLM.

## 2. How to serve an integer artifact

Same pinned image as BF16 (`inference/vllm-apertus2.toml`, vLLM `0.28.0+apertus2.200556e64`).
vLLM reads the compressed-tensors `quantization_config` from `config.json`, so there is no
`--quantization` flag. One change from the BF16 command line is **required**:

```text
--moe-backend marlin      # BF16 uses triton; the triton INT kernel rejects Chonk's SSSGLU activation
```

Everything else can stay as in BF16: `--dtype bfloat16 --trust-remote-code`, DP=4 x EP,
`--all2all-backend allgather_reducescatter`, `--max-num-seqs 8`, and
`--max-num-batched-tokens 512`. The working settings are recorded in
[`loader_profile.int-marlin.yaml`](../member_1_quantization/loader_profile.int-marlin.yaml).
One node (4 GH200) is enough for every variant at 4096 context.

`inference/chonk_vllm.py` currently hardcodes `moe_backend: triton`, and
`configs/int8.yaml` / `configs/int4.yaml` are still `blocked_framework_validation`.
Both are Member 3's files. Enabling them for a quantized run needs a small change
there, such as a `MOE_BACKEND` override.

A ready one-node job that serves any HF directory and runs sanity requests:

```bash
cd <git archive of this repo on Clariden>
sbatch --account=infra01 --export=ALL,VARIANT=int8,MOE_BACKEND=marlin,MODEL_DIR=<weights dir> \
  experiments/chonk_quantization/member_1_quantization/smoke_test.sbatch
```

## 3. What has been verified

Each item below lists its evidence; the full table is in
[report section 2.3](../report/02_methods.md#23-correctness-and-loading-gates).

| Check | Result | Evidence |
| --- | --- | --- |
| Hashes, structure, coverage vs source | passed | jobs 4089128, 4088956; re-checked after copy 4089697 |
| Format vs compressed-tensors' own unpacker (inside the image) | passed | same jobs |
| Dequantization error vs BF16 weights | at the RTN bound (0.5 step) for every tensor | `inventory.json` per artifact |
| vLLM load + greedy generation | passed | jobs 4089366 (INT8), 4089260 (INT4), BF16 ref 4089066 |
| Mean NLL on 5 short fixed texts (169 tokens) | BF16 1.4487, INT8 1.4505, INT4 1.4626 | [smoke-20261202.json](../member_1_quantization/reports/smoke-20261202.json) |

The NLL row is a sanity check that the models are not broken. **It is not a quality result.**

## 4. For Member 3 (performance)

- **Kernel confounder.** Experts run on Triton (BF16) vs Marlin (INT). Dense and shared MLPs
  run on Machete (INT). Report speedups with this caveat, or also run BF16 on a
  Marlin-capable path if one exists for SSSGLU.
- **Memory.** Post-load `nvidia-smi` shows about 88.5 GB/GPU for *all* variants, because vLLM
  fills KV cache up to `gpu_memory_utilization`. Use weight memory from the vLLM log or
  the manifests' `weights_storage.representation_bytes`, plus the KV-cache size the engine reports.
- **Startup time.** Time to a healthy server in the smoke tests was BF16 660 s, INT8 370 s,
  INT4 220 s. That is a single measurement per variant; re-measure under your protocol.
- **Formal acceptance.** Please record your formal loading acceptance in the manifests'
  `validation` block when the benchmark runs. The `tested_loader_profile_sha256` there
  refers to the Member 1 profile.

## 5. For Member 2 (quality)

- Use the same `artifact_id`s and tokenizer as BF16; token ids are identical across variants.
- `prompt_logprobs` works through the vLLM completions API on these servers (smoke client).
  The **rolling-likelihood gate** under your protocol is still `not_run`.
- **Where to look first:** INT4 weight error is large (median 12%, max 27% per tensor; shared experts
  are the worst). If INT4 quality drops too much, the next method is GPTQ/AWQ with the
  same scope and format, so the serving setup above stays valid. Tell Member 1.

## 6. Still open

| Item | Owner |
| --- | --- |
| Confirm with Allen Huang that `base-iter-0059604` is the 1T-token target (manifests say `training_tokens_verified: false`) | Member 1 (needs the provider) |
| Formal performance benchmark and loading acceptance for INT8/INT4 | Member 3 |
| Rolling-likelihood gate and quality protocol for INT8/INT4 | Member 2 |
| Enable `--moe-backend marlin` in `inference/chonk_vllm.py` / `configs/int*.yaml` | Member 3 |

## 7. Reproduce from scratch

All commands are in the job scripts' headers. In order:

1. `export_checkpoint --plan-only` (headers only).
2. `export_job.sbatch` (export + container validation).
3. `smoke_test.sbatch` (vLLM load/generation).
4. `relocate_artifacts.sbatch` (durable copy + re-validation).

Each export takes under 3 minutes on one `debug` node. CSCS SSH certificates last one day;
renew them at user-account.cscs.ch before using the cluster.
