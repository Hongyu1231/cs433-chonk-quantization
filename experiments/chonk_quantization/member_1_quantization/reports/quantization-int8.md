# INT8 (W8A16) RTN per-channel artifact (v2)

## Status: `validated` (static + container cross-check + vLLM load/generation). Member 3 benchmark acceptance pending.

v2 replaces v1 (`chonk-base-0059604-w8a16-rtn-channel-v1`, job 4088829). The tensor data is the same,
but v1's `config.json` wrote per-channel `group_size: null`, which the pinned vLLM INT8 MoE path
rejects (`assert self.group_size == -1`, job 4089027). v2 writes -1. v1 stays on scratch as evidence only.

| Item | Value |
| --- | --- |
| Source | `/capstor/store/cscs/swissai/infra01/apertus_checkpoints/v2/hf/chonk/pretraining/base_model/base-iter-0059604` (HF BF16, 44 shards, 216,537,179,792 tensor bytes) |
| Code | commit `8b98d7f` (`git archive` copy), RTN exporter + validator |
| Job | Slurm 4089128, `debug` partition, 1 node (`nid007276`), 5:43 total, exit 0 |
| Export wall time | 2:52.6 |
| Artifact | `/capstor/store/cscs/swissai/infra01/users/hongyuchen/cs433/chonk_quantization/artifacts/chonk-base-0059604-w8a16-rtn-channel-v2/` (`artifact.json`, `inventory.json`, `weights/`) |
| Validation report | `/capstor/store/cscs/swissai/infra01/users/hongyuchen/cs433/chonk_quantization/artifacts/chonk-base-0059604-w8a16-rtn-channel-v2-validation-4089128/validation-report.json` |

## Format

W8A16, symmetric RTN (scale = absmax / 127, BF16 scales, no zero-points, no calibration),
one scale per output channel. compressed-tensors `pack-quantized`: `weight_packed` int32, `weight_scale` BF16,
`weight_shape` int64. Scope: 30,078 MLP tensors (9,984 x 3 routed expert, 39 x 3 shared,
3 x 3 dense). Routers, latent projections, attention/KDA, embeddings, `lm_head`, and norms
are copied unchanged (900 tensors).

## Storage

| | Bytes | Ratio vs BF16 source |
| --- | --- | --- |
| Tensor bytes | 112,502,656,112 | 0.5196 |
| On disk (`du -sh weights`) | 105G | |

## Weight reconstruction error (per tensor, from `inventory.json`, all 30,078 tensors)

Relative Frobenius error = ||W_q - W|| / ||W||. Max per-element error is exactly 0.5
quantization steps for every tensor, which is the RTN bound.

| Group | n | Median rel. error | Max rel. error |
| --- | --- | --- | --- |
| routed experts | 29,952 | 0.00878 | 0.03870 |
| shared experts | 117 | 0.02313 | 0.05564 |
| dense MLP layer 0 / 1 / 2 | 3 each | 0.0120 / 0.0114 / 0.0150 | 0.0184 / 0.0122 / 0.0154 |

## Validation checks (job 4089128, inside the vLLM container)

| Check | Result |
| --- | --- |
| manifest, config | passed |
| hashes (index + 44 shards) | passed |
| structure (91,134 tensors; 30,078 quantized modules) | passed |
| coverage vs source (30,978 source tensors) | passed |
| numerics: 64 quantized samples (first and last expert of sampled banks); 64 copied tensors byte-identical | passed; worst 0.5000 step, worst sampled rel. error 0.0262 |
| compressed_tensors unpack cross-check | **passed** (compressed-tensors 0.17.0, 64 matrices) |
| generation / tokenized requests / rolling likelihood | not_run (Member 3 / Member 2) |

## vLLM loading and generation (smoke test, 2026-12-02)

Same pinned image (vLLM 0.28.0+apertus2.200556e64, torch 2.13.0a0, compressed-tensors 0.17.0). One node, 4 GH200, DP=4 x EP, `allgather_reducescatter`,
`max_model_len` 4096, `max_num_seqs` 8, `gpu_memory_utilization` 0.90. The INT model
needs `--moe-backend marlin`. Summary: [smoke-20261202.json](smoke-20261202.json).

| | BF16 reference (job 4089066, `--moe-backend triton`) | This artifact (job 4089366, `--moe-backend marlin`) |
| --- | --- | --- |
| Kernels | Triton MoE | Machete (dense/shared MLPs) + Marlin WNA16 MoE (routed experts) |
| Seconds until `/health` | 660 | 370 |
| Greedy generations identical to BF16 (4 prompts, 64 tokens) | - | 3 of 4 (prompt 2 is worded differently from its first token on) |
| Pooled mean NLL, 5 fixed texts (169 scored tokens, same token ids) | 1.4487 | 1.4505 (+0.0018) |

Five texts is far too few to measure quality. This only shows that the model loads,
computes sensible logits, and is not broken. Formal loss/PPL is Member 2's gate.
GPU memory after load is ~88.5 GB/GPU for every variant, because vLLM pre-allocates
KV cache up to 90% of memory. It is not a weight-memory measurement.

Failed attempts (kept as evidence):
- 4089027: INT8 v1 config rejected (`group_size` null instead of -1).

## Caveats

- Weight error is not model quality. Member 2 must measure loss/PPL on the fixed protocol.
- Per-channel INT8 error is about 1% for the median expert. Shared experts are worst (up to 5.6%), consistent with outlier columns.
- The canonical copy is on capstor (relocation job 4089697 re-checked every shard hash).
  The iopsstor scratch originals may be cleaned up.
