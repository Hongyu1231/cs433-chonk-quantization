# Grouped FP8/MXFP4 export: 37 Chonk variants (2026-12-03)

## Status: exported and statically validated (37/37). Runtime loading `not_run`.

| Item | Value |
| --- | --- |
| Job | Slurm 4100687, `debug` partition, 1 exclusive GH200 node, 23:07 total, exit 0 |
| Code | commit `19056e7f`, uploaded archive SHA256 `21c121c0...b4db` (verified in the job) |
| Exporter SHA256 | `19aa89d2...dbee` |
| Source | HF BF16 `base-iter-0059604` (index SHA256 `69bb4ab6...d740`), same as the BF16 control |
| Weight bank | 216.5 GB, manifest SHA256 `c741618e...c041`; written once, never modified |
| Container format check | passed in the pinned image (torch 2.13.0a0, compressed-tensors 0.17.0, safetensors 0.8.0), jobs 4100674 and 4100687 |
| Output root (CSCS) | `/capstor/store/cscs/swissai/infra01/users/hongyuchen/cs433/chonk_quantization/grouped-fp-20261203-v1/artifacts/<variant_id>/` |
| Disk used | 355 GB in total. Unchanged groups are hard links into the bank |
| Machine-readable summary | [grouped-export-20261203.json](grouped-export-20261203.json) (artifact IDs, manifest/report SHA256 per variant) |

Each artifact changes exactly one group and keeps every other tensor byte-identical to the bank.
Point a loader at `<variant_id>/weights`. `artifact.json` and `validation/validation-report.json`
sit next to it. Artifact IDs follow `chonk-c741618e722b-<variant_id>-19aa89d2`.

## What the static validation checked (every variant)

- Structure, exact tensor coverage, exactly one changed group, and `quantization_config` metadata.
- SHA256 of every newly written shard, plus hard-link identity of every shared shard to the bank.
  Shared shard contents were hashed once at bank verification, not per variant.
- 16 sampled quantized tensors decoded and compared with the BF16 source, plus 16 sampled preserved tensors compared byte-for-byte.

No model was loaded in this export job. **Update 2026-12-04:** all 37 variants have since been loaded in vLLM and generate;
15 load natively and 22 through a dequantize-on-load adapter. See [grouped-smoke-20261204.md](grouped-smoke-20261204.md).

## Results

"New GB" is the size of the rewritten group (FP8/FP4 payload plus scales). "Model GB" is the
full model size for that variant (BF16 = 216.5). "Max abs err" is the largest sampled
element error against BF16. It is absolute, not relative: router, latent-up and gate weights have larger magnitudes.

| Variant | Quantized tensors | New GB | Model GB | Max abs err (sampled) | Static | Loader status | Loader requirement |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| `baseline-bf16` | 0 | 0.00 | 216.5 | - | passed | unverified | - |
| `moe_shared_input-fp8` | 78 | 0.54 | 216.0 | 0.223 | passed | unverified | - |
| `moe_shared_input-fp4` | 78 | 0.29 | 215.7 | 1.94 | passed | unverified | - |
| `moe_shared_output-fp8` | 39 | 0.27 | 216.3 | 0.103 | passed | unverified | - |
| `moe_shared_output-fp4` | 39 | 0.14 | 216.1 | 0.781 | passed | unverified | - |
| `moe_router-fp8` | 39 | 0.04 | 216.5 | 0.241 | passed | adapter_required | The pinned router bypasses quant_config; a router quantization adapter is required. |
| `moe_router-fp4` | 39 | 0.02 | 216.5 | 1 | passed | adapter_required | The pinned router bypasses quant_config; a router quantization adapter is required. |
| `moe_latent_down-fp8` | 39 | 0.25 | 216.3 | 0.0346 | passed | unverified | - |
| `moe_latent_down-fp4` | 39 | 0.13 | 216.2 | 0.102 | passed | unverified | - |
| `moe_expert_input-fp8` | 19,968 | 68.72 | 147.9 | 0.0201 | passed | adapter_required | Independent W13/W2 precision requires a fused-MoE loader/kernel adapter. |
| `moe_expert_input-fp4` | 19,968 | 36.50 | 115.6 | 0.105 | passed | adapter_required | Independent W13/W2 precision requires a fused-MoE loader/kernel adapter. |
| `moe_expert_output-fp8` | 9,984 | 34.36 | 182.2 | 0.0218 | passed | adapter_required | Independent W13/W2 precision requires a fused-MoE loader/kernel adapter. |
| `moe_expert_output-fp4` | 9,984 | 18.25 | 166.1 | 0.121 | passed | adapter_required | Independent W13/W2 precision requires a fused-MoE loader/kernel adapter. |
| `moe_latent_up-fp8` | 39 | 0.25 | 216.3 | 0.246 | passed | unverified | - |
| `moe_latent_up-fp4` | 39 | 0.13 | 216.2 | 3 | passed | unverified | - |
| `attention_qkv-fp8` | 33 | 0.21 | 216.3 | 0.103 | passed | unverified | - |
| `attention_qkv-fp4` | 33 | 0.11 | 216.2 | 1 | passed | unverified | - |
| `attention_output-fp8` | 11 | 0.14 | 216.4 | 0.112 | passed | unverified | - |
| `attention_output-fp4` | 11 | 0.08 | 216.3 | 0.969 | passed | unverified | - |
| `attention_gate-fp8` | 11 | 0.14 | 216.4 | 0.281 | passed | unverified | - |
| `attention_gate-fp4` | 11 | 0.08 | 216.3 | 1.75 | passed | unverified | - |
| `kda_qkv-fp8` | 93 | 1.19 | 215.3 | 0.179 | passed | adapter_required | KDA quantized loading requires a pinned-model adapter and a runtime check. |
| `kda_qkv-fp4` | 93 | 0.63 | 214.8 | 0.875 | passed | adapter_required | KDA quantized loading requires a pinned-model adapter and a runtime check. |
| `kda_beta-fp8` | 31 | 0.00 | 216.5 | 0.183 | passed | adapter_required | KDA quantized loading requires a pinned-model adapter and a runtime check. |
| `kda_beta-fp4` | 31 | 0.00 | 216.5 | 0.969 | passed | adapter_required | KDA quantized loading requires a pinned-model adapter and a runtime check. |
| `kda_decay_input-fp8` | 31 | 0.01 | 216.5 | 0.0391 | passed | adapter_required | KDA quantized loading requires a pinned-model adapter and a runtime check. |
| `kda_decay_input-fp4` | 31 | 0.01 | 216.5 | 0.148 | passed | adapter_required | KDA quantized loading requires a pinned-model adapter and a runtime check. |
| `kda_decay_output-fp8` | 31 | 0.01 | 216.5 | 0.0915 | passed | adapter_required | KDA quantized loading requires a pinned-model adapter and a runtime check. |
| `kda_decay_output-fp4` | 31 | 0.01 | 216.5 | 0.438 | passed | adapter_required | KDA quantized loading requires a pinned-model adapter and a runtime check. |
| `kda_gate_input-fp8` | 31 | 0.01 | 216.5 | 0.0368 | passed | adapter_required | KDA quantized loading requires a pinned-model adapter and a runtime check. |
| `kda_gate_input-fp4` | 31 | 0.01 | 216.5 | 0.219 | passed | adapter_required | KDA quantized loading requires a pinned-model adapter and a runtime check. |
| `kda_gate_output-fp8` | 31 | 0.01 | 216.5 | 0.181 | passed | adapter_required | KDA quantized loading requires a pinned-model adapter and a runtime check. |
| `kda_gate_output-fp4` | 31 | 0.01 | 216.5 | 1 | passed | adapter_required | KDA quantized loading requires a pinned-model adapter and a runtime check. |
| `kda_output-fp8` | 31 | 0.40 | 216.1 | 0.183 | passed | adapter_required | KDA quantized loading requires a pinned-model adapter and a runtime check. |
| `kda_output-fp4` | 31 | 0.21 | 216.0 | 0.969 | passed | adapter_required | KDA quantized loading requires a pinned-model adapter and a runtime check. |
| `kda_convolution-fp8` | 93 | 0.00 | 216.5 | 0.335 | passed | adapter_required | KDA quantized loading requires a pinned-model adapter and a runtime check.; Convolution weights use a custom row-major [C, product(other dims)] layout; standard compressed-tensors Linear loading does not implement this reshape. |
| `kda_convolution-fp4` | 93 | 0.00 | 216.5 | 1.88 | passed | adapter_required | KDA quantized loading requires a pinned-model adapter and a runtime check.; Convolution weights use a custom row-major [C, product(other dims)] layout; standard compressed-tensors Linear loading does not implement this reshape. |

## Reading the table

- **Only the routed-expert groups change model size materially.** `moe_expert_input` saves
  68.6 GB (FP8) / 100.9 GB (FP4), and `moe_expert_output` saves 34.3 / 50.4 GB. Every other single
  group saves at most 1.7 GB, so its variant stays at 214.8-216.5 GB. Those variants
  isolate *sensitivity* (quality impact per group); they do not test compression.
- **Loader status is recorded honestly per artifact.** `unverified` means the pinned vLLM may read the
  standard compressed-tensors layout, but nobody has tried it. `adapter_required` means the exporter already knows the pinned
  model needs code changes:
  - routers: the pinned router bypasses `quant_config`;
  - routed experts: the fused MoE path expects W13 and W2 at the same precision;
  - all KDA groups: need a model adapter;
  - KDA convolution: also uses a custom `flattened_rows_v1` reshape.
- **Baseline-bf16** links the entire bank. It is the identity control for the same artifact layout.

## Hand-off

- **Member 3:** framework loading, actual activation dtype, kernel selection, generation,
  throughput and memory. Start with the `unverified` variants: shared experts, latent
  projections, and full attention. The `adapter_required` ones need the loader work listed above.
  Record acceptance in each manifest's `validation` block.
- **Member 2:** use the same artifact IDs and tokenizer (SHA256 `c8590376...b020`, identical in all 37).
  Rolling likelihood and quality are `not_run`.
