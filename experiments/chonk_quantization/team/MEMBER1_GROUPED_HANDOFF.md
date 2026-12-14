# Member 1 handoff: 37 grouped FP8/MXFP4 Chonk artifacts (2026-12-03)

Member 1's grouped export is complete: one BF16 baseline plus FP8 and MXFP4 for each
of the 18 weight groups. All 37 artifacts are exported on CSCS and passed static
validation. Full results:
[grouped-export-20261203.md](../member_1_quantization/reports/grouped-export-20261203.md).

**Update 2026-12-04: all 37 load in vLLM and generate** (pinned Apertus2 image, BF16 benchmark server flags).
15 load natively; the 22 `adapter_required` variants load through a dequantize-on-load adapter, which gives the
right weights for quality work but no memory or speed benefit. Details, the vLLM FP8 bug, and per-variant results:
[grouped-smoke-20261204.md](../member_1_quantization/reports/grouped-smoke-20261204.md).

## 1. Where the artifacts are

```text
/capstor/store/cscs/swissai/infra01/users/hongyuchen/cs433/chonk_quantization/grouped-fp-20261203-v1/artifacts/<variant_id>/
    weights/                         # HF directory: point the loader here
    artifact.json                    # manifest (status: unverified)
    inventory.json
    validation/validation-report.json
```

- **Variant IDs:** `baseline-bf16`, plus `<group>-fp8` and `<group>-fp4`. The 18 groups are listed in
  [GROUPED_EXPORTS.md](../member_1_quantization/GROUPED_EXPORTS.md).
- **Artifact IDs:** `chonk-c741618e722b-<variant_id>-19aa89d2`, which encodes the bank hash and the exporter hash.
- **Overall status:** `artifacts/sweep-status.json` says `all_exported_static_passed`.
- **Storage:** unchanged groups are hard links into `../bank/`, so the bank must never be edited.

| Fixed across all 37 | Value |
| --- | --- |
| Source | HF BF16 `base-iter-0059604`, same as the BF16 control (job 3980572) |
| Tokenizer SHA256 | `c85903769250eaa7553d83f13a2e2bf96866e76b320a581210d4bfddf820b020` |
| Method | RTN, no calibration data |
| FP8 format | E4M3FN, 128x128 blocks, FP32 scales |
| FP4 format | MXFP4 E2M1, groups of 32, E8M0 scales |
| Requested activations | BF16 |
| Code | commit `19056e7f`, export job 4100687 (`debug`, 23 min) |

## 2. Which variants change the model size

Only the routed experts are big.

| Variant | Model size (BF16 = 216.5 GB) |
| --- | --- |
| `moe_expert_input-fp8` | 147.9 GB |
| `moe_expert_input-fp4` | 115.6 GB |
| `moe_expert_output-fp8` | 182.2 GB |
| `moe_expert_output-fp4` | 166.1 GB |
| Any other group | 214.8-216.5 GB |

So the other 32 variants test *sensitivity*: how much quality a single group costs. They are not compression tests.

## 3. For Member 3 (loading and performance)

Every manifest records `loader_compatibility`:

| Loader status | Groups | What is needed |
| --- | --- | --- |
| `unverified` | `moe_shared_*`, `moe_latent_*`, `attention_*`, `baseline-bf16` | Standard compressed-tensors layout; try these first. |
| `adapter_required` | `moe_router` | The pinned router bypasses `quant_config`. |
| `adapter_required` | `moe_expert_input`, `moe_expert_output` | The fused MoE path needs W13 and W2 at the same precision. These variants deliberately differ. |
| `adapter_required` | all `kda_*` | KDA quantized loading needs a model adapter. |
| `adapter_required` | `kda_convolution` | Also uses the custom `flattened_rows_v1` reshape. |

Runtime status as of 2026-12-04 ([smoke report](../member_1_quantization/reports/grouped-smoke-20261204.md)):
- **`unverified` groups load natively.** FP8 needs the bug fix in
  [vllm_shim/sitecustomize.py](../member_1_quantization/vllm_shim/sitecustomize.py): the pinned vLLM crashes on
  weight-only block FP8 (`is_static_input_scheme` is `None`, not `False`). Put that directory first on `PYTHONPATH`, or patch vLLM.
- **`adapter_required` groups run through a dequantize-on-load adapter.** Build a view with
  [prepare_dequant_views.py](../member_1_quantization/prepare_dequant_views.py), then serve it with the shim and
  `CHONK_DEQUANT_MAP` (see [smoke_grouped.sbatch](../member_1_quantization/smoke_grouped.sbatch)). The 22 views already exist under
  `grouped-fp-20261203-v1/runtime-views/`. This is fine for quality, but memory and speed for these groups still need real quantized loaders.
- **Set `VLLM_ENGINE_READY_TIMEOUT_S=1800`.** A normal load takes 500-630 s, and the default limit is 600 s.

Lessons from the INT8/INT4 run carry over:
- Chonk's SSSGLU is not supported by the Triton WNA16 MoE kernel.
- Post-load `nvidia-smi` memory is KV-cache-dominated; use weight bytes instead.

Record formal acceptance in each manifest's `validation` block.

## 4. For Member 2 (quality)

- Use the artifact IDs above and the shared tokenizer. Token IDs are identical across all 37 variants.
- Rolling likelihood, loss/PPL and task quality are `not_run`. The smoke test scores only 199 tokens: enough to show
  every variant works, not enough to rank them.
- All 37 can be served now. For the 22 adapter variants, quality numbers from the adapter are valid.
- **Where to look first:** sampled FP4 errors are far larger than FP8 errors for the small,
  high-magnitude groups: router, latent-up, attention gate, and KDA convolution. See the report table.
  In the smoke test the largest NLL increases were `kda_convolution-fp4` (+0.015) and `kda_output-fp4` (+0.012).

## 5. Still open

| Item | Owner |
| --- | --- |
| Confirm `base-iter-0059604` is the 1T-token target (`training_tokens_verified: false`) | Member 1 (provider: Allen Huang) |
| Real quantized loaders (memory and speed) for the 22 adapter variants; report the FP8 bug to vLLM | Member 3 |
| Quality protocol and runs | Member 2 |
| Storage: 355 GB on infra01 capstor (store is 92% full) | Team: confirm it may stay |

## 6. Reproduce

```bash
sbatch --account=infra01 -p debug -t 01:30:00 \
  --export=ALL,WORKERS=32,SOURCE_MANIFEST=<source.json>,EXPORT_ROOT=<new root>,SOURCE_ARCHIVE=<git archive>,PRODUCER_GIT_COMMIT=<commit>,SOURCE_SNAPSHOT_SHA256=<archive sha> \
  experiments/chonk_quantization/member_1_quantization/export_grouped.sbatch
```

The sweep can resume after an interruption: completed variants are re-validated, not re-exported.
If a job dies while building the bank, delete the partial `bank/` directory first.
