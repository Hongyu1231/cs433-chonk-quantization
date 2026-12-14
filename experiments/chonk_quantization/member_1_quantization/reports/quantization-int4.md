# INT4 (W4A16) RTN group-128 artifact

## Status: `validated` (static + container cross-check + vLLM load/generation). Member 3 benchmark acceptance pending.

| Item | Value |
| --- | --- |
| Source | `/capstor/store/cscs/swissai/infra01/apertus_checkpoints/v2/hf/chonk/pretraining/base_model/base-iter-0059604` (HF BF16, 44 shards, 216,537,179,792 tensor bytes) |
| Code | commit `28ebe4a` (`git archive` copy), RTN exporter + validator |
| Job | Slurm 4088830, `debug` partition, 1 node (`nid005421`), 4:36 total, exit 0 |
| Export wall time / peak RSS | 2:54.8 / 0.69 GB |
| Artifact | `/capstor/store/cscs/swissai/infra01/users/hongyuchen/cs433/chonk_quantization/artifacts/chonk-base-0059604-w4a16-rtn-g128-v1/` (`artifact.json`, `inventory.json`, `weights/`) |
| Validation report | `/capstor/store/cscs/swissai/infra01/users/hongyuchen/cs433/chonk_quantization/artifacts/chonk-base-0059604-w4a16-rtn-g128-v1-validation-4088830/validation-report.json` |

## Format

W4A16, symmetric RTN (scale = absmax / 7, BF16 scales, no zero-points, no calibration),
one scale per 128 input elements. compressed-tensors `pack-quantized`: `weight_packed` int32, `weight_scale` BF16,
`weight_shape` int64. Scope: 30,078 MLP tensors (9,984 x 3 routed expert, 39 x 3 shared,
3 x 3 dense). Routers, latent projections, attention/KDA, embeddings, `lm_head`, and norms
are copied unchanged (900 tensors).

## Storage

| | Bytes | Ratio vs BF16 source |
| --- | --- | --- |
| Tensor bytes | 61,942,717,040 | 0.2861 |
| On disk (`du -sh weights`) | 58G | |

## Weight reconstruction error (per tensor, from `inventory.json`, all 30,078 tensors)

Relative Frobenius error = ||W_q - W|| / ||W||. Max per-element error is exactly 0.5
quantization steps for every tensor, which is the RTN bound.

| Group | n | Median rel. error | Max rel. error |
| --- | --- | --- | --- |
| routed experts | 29,952 | 0.12085 | 0.27172 |
| shared experts | 117 | 0.18238 | 0.21784 |
| dense MLP layer 0 / 1 / 2 | 3 each | 0.1389 / 0.1336 / 0.1463 | 0.1403 / 0.1337 / 0.1556 |

## Validation checks (job 4088830)

| Check | Result |
| --- | --- |
| manifest, config | passed |
| hashes (index + 44 shards) | passed |
| structure (91,134 tensors; 30,078 quantized modules) | passed |
| coverage vs source (30,978 source tensors) | passed |
| numerics: 64 quantized samples (first and last expert of sampled banks); 64 copied tensors byte-identical | passed; worst 0.5000 step, worst sampled rel. error 0.1998 |
| compressed_tensors unpack cross-check | not_run in job 4088830; **passed** in re-validation job 4088956 (commit `29ac95c`): compressed-tensors 0.17.0 `compressors.pack_quantized.unpack_from_int32` reproduced the exporter's codes for all 64 sampled matrices |
| generation / tokenized requests / rolling likelihood | not_run (Member 3 / Member 2) |

## vLLM loading and generation (smoke test, 2026-12-02)

Same pinned image (vLLM 0.28.0+apertus2.200556e64, torch 2.13.0a0, compressed-tensors 0.17.0). One node, 4 GH200, DP=4 x EP, `allgather_reducescatter`,
`max_model_len` 4096, `max_num_seqs` 8, `gpu_memory_utilization` 0.90. The INT model
needs `--moe-backend marlin`. Summary: [smoke-20261202.json](smoke-20261202.json).

| | BF16 reference (job 4089066, `--moe-backend triton`) | This artifact (job 4089260, `--moe-backend marlin`) |
| --- | --- | --- |
| Kernels | Triton MoE | Machete (dense/shared MLPs) + Marlin WNA16 MoE (routed experts) |
| Seconds until `/health` | 660 | 220 |
| Greedy generations identical to BF16 (4 prompts, 64 tokens) | - | 2 of 4 (prompt 2 reworded; prompt 3 diverges after 145 characters) |
| Pooled mean NLL, 5 fixed texts (169 scored tokens, same token ids) | 1.4487 | 1.4626 (+0.0139) |

Five texts is far too few to measure quality. This only shows that the model loads,
computes sensible logits, and is not broken. Formal loss/PPL is Member 2's gate.
GPU memory after load is ~88.5 GB/GPU for every variant, because vLLM pre-allocates
KV cache up to 90% of memory. It is not a weight-memory measurement.

Failed attempts (kept as evidence):
- 4089028: `--moe-backend triton` failed with "kernel does not support MoEActivation.SSSGLU". Marlin supports it.

## Caveats

- Weight error is not model quality. Member 2 must measure loss/PPL on the fixed protocol.
- INT4 RTN weight error is ~12% median and up to 27%. If Member 2 sees a large quality drop, GPTQ/AWQ (calibrated) is the next candidate, using the same scope and format so loaders stay unchanged.
- The canonical copy is on capstor (relocation job 4089697 re-checked every shard hash).
  The iopsstor scratch originals may be cleaned up.
