# Quantization method selection record (Member 1)

This is a decision-record template, not a claim that Chonk supports INT8/INT4.
For every candidate, record the check date, container versions, model-layer
mapping, and failure reason. Generic format support is a candidate signal only;
the final conclusion must come from a real check of the pinned image and Chonk
loader.

## Decision identity

| Field | Value |
| --- | --- |
| `decision_id` | `REPLACE_WITH_DATE_AND_VARIANT` |
| `variant_id` | `int8` or `int4` |
| Source checkpoint | `REPLACE_WITH_CONFIRMED_HF_PATH` |
| Source checkpoint revision/hash | `REPLACE_WITH_HASH` |
| Tokenizer revision/hash | `REPLACE_WITH_HASH` |
| Container EDF/digest | `REPLACE_WITH_EDF_AND_DIGEST` |
| vLLM / compressed-tensors / Transformer Engine versions | `REPLACE_WITH_RUNTIME_VERSIONS` |
| Status | `draft` / `unverified` / `validated` / `rejected` |

## Candidate decision table

Every row needs a raw evidence path or command. “It should be supported” is not
evidence.

| Candidate | Target format | Method | Weight granularity | Group size | Activation dtype | Calibration | Target modules | Conclusion/evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | W8A16, compressed-tensors `pack-quantized` | RTN, symmetric, absmax/127 | per output channel | `null` | bfloat16 | none (data-free) | routed expert banks, shared experts, dense MLPs (FP8=1 scope) | `unverified`: export + static/numerical checks pass on a synthetic checkpoint (`tests/test_chonk_member1_export.py`); not yet run on Chonk; vLLM load untested |
| B | W4A16, compressed-tensors `pack-quantized` | RTN, symmetric, absmax/7 | per group along input dim | 128 | bfloat16 | none (data-free) | same as A | `unverified`: same evidence as A |

## Questions that must be answered

1. Does pinned vLLM register the Chonk model class and recognize the actual tensor
   names for KDA, latent, SSSGLU, and routed/shared/dense MLP layers?
2. Does the candidate format have a matching dense Linear and fused-MoE kernel?
   Record GH200/SM90, CUDA, PyTorch, Transformer Engine, and compressed-tensors
   versions separately.
3. Which modules are quantized and which remain BF16? Record router, norm,
   embedding, output head, attention, and latent projection one by one.
4. Does the method require calibration? If yes, record calibration data revision,
   token count, context length, BOS rule, and coverage for every expert. Keep the
   calibration set disjoint from the quality-evaluation set.
5. Do quantized metadata, scales/zero-points, padding, and fused-MoE shapes meet
   the loader contract?
6. What are maximum and relative errors in the tiny numerical test against the
   BF16 reference, and what are the token/logit checks? Record raw logs on failure;
   do not write only “pass”.

## Status gates

- `draft`: the plan has not been checked in the pinned image; do not export a
  complete model.
- `unverified`: a candidate exists, but Chonk loader/kernel or format support is
  not proven.
- `validated`: tiny checks, artifact integrity, and Member 3's container
  load/generation check all pass.
- `rejected`: record the exact error, versions, and alternatives; do not rename
  the format to disguise an unsupported path.

After Member 1 completes this record, Member 3 reviews it in the loading
contract. Member 2 adds the artifact to formal quality comparisons only after
the artifact reaches `validated`.

## Current decision (2026-12-02, status `validated`)

**Why RTN first.** It needs no calibration data, so it can't leak into Member 2's
evaluation set. It also treats all 256 routed experts the same, so there are no
expert-coverage gaps from sparse routing. It runs on CPU only. It is the baseline
that GPTQ/AWQ would need to beat later, if the RTN W4A16 quality loss turns out too large.

**Implementation.** `export_checkpoint.py` (+ `rtn.py`, `safetensors_io.py`) streams
each shard and quantizes MLP-scope weights one expert matrix at a time. It writes
`<module>.weight_packed` (int32), `weight_scale` (BF16) and `weight_shape` (int64), and
adds a compressed-tensors `quantization_config` to `config.json`. Every other tensor is
copied byte-for-byte. The stacked expert banks `mlp.experts.gate_up_proj` /
`down_proj` (`[E, out, in]`) are also supported and stay stacked.

**Real checkpoint layout (headers read 2026-12-02, no tensor data).** The benchmark
HF export (`.../hf/chonk/pretraining/base_model/base-iter-0059604`, 30,978 tensors,
44 shards) stores experts **per expert**: `mlp.experts.N.{gate,up,down}_proj.weight`,
all 2D BF16. That is the standard compressed-tensors/vLLM MoE layout. Shapes per
expert are gate/up `[1920, 1792]` and down `[1792, 1920]`. Shared experts are
gate/up `[1920, 3584]` and down `[3584, 1920]`. Dense MLPs (layers 0-2) are gate/up
`[8960, 3584]` and down `[3584, 8960]`. All input dims divide by 128. In-scope count:
9,984 x 3 expert + 39 x 3 shared + 3 x 3 dense = 30,078 tensors. Routers (`mlp.gate.weight`,
`mlp.gate.qb_beta` F32) and `latent_{up,down}_proj` stay BF16/F32.

**Open gates, in order:**

1. `--plan-only` on the real HF export: confirm tensor names, shapes, BF16 dtype, and
   that the quantized count is 30,078.
2. Full export on a CPU node; `validate_checkpoint.py --samples 0` inside the vLLM
   container. There, the `compressed_tensors_unpack` check confirms the packing
   layout with the framework's own unpacker. Outside the container it reports `not_run`.
3. Member 3: does the pinned vLLM Chonk model route `quant_config` to its FusedMoE
   and dense MLP layers, and does its `load_weights` expert mapping accept
   `experts.N.*_proj.weight_packed/scale/shape`? If not, the loader needs an adapter.
   This is the main risk.
4. If step 3 is blocked, the cheaper fallback is vLLM *online* integer quantization
   (`int8_per_channel_static` / `int4_per_group_32`), mirroring the existing `FP8=1`
   switch. Record it as a separate method, because no artifact is stored.

## Gate 1 result: `--plan-only` on the real export (2026-12-01 23:46 UTC, header reads only)

Ran on the Clariden login node with code from commit `96e2bd8`.
Outputs: `$SCRATCH/tmp/chonk-quantization/plans/{int8,int4}-20261201T234617Z/export-plan.json`.

| Variant | Quantized tensors | Copied tensors | Source bytes | Projected bytes | Ratio |
| --- | --- | --- | --- | --- | --- |
| W8A16 per-channel | 30,078 | 900 | 216,537,179,792 | 112,502,656,112 | 0.520 |
| W4A16 group 128 | 30,078 | 900 | 216,537,179,792 | 61,942,717,040 | 0.286 |

The in-scope (MLP) weights are 208,296,345,600 bytes, 96.2% of tensor bytes. The
remaining 8.24 GB (embeddings, `lm_head`, attention/KDA, routers, latent projections,
norms) stays BF16/F32, which bounds the achievable ratio. No tensor failed the
scope/dtype/divisibility checks. Status remains `unverified` (gates 2-4 open).

## Gate 2 result: full export + static validation (2026-12-02)

Both artifacts were exported on one `debug` node each (jobs 4088829, 4088830; ~2.5-3 min
export wall time, <1 GB RSS) and passed manifest, hash, config, structure, coverage, and
numerical checks. See [reports/quantization-int8.md](reports/quantization-int8.md) and
[reports/quantization-int4.md](reports/quantization-int4.md). Re-validation job 4088956
(commit `29ac95c`, 5:09) passed every check for both artifacts. That includes the
compressed-tensors 0.17.0 unpack cross-check inside the pinned vLLM image, which
confirms the packing layout. Still open: gates 3-4 (Member 3 vLLM load/generation).

## Gates 3-4 result: vLLM load and generation (2026-12-02)

Two loader problems were found and fixed. Neither was in the weight data:

1. **INT8 config encoding.** The pinned vLLM 0.28 `CompressedTensorsWNA16MoEMethod`
   asserts `group_size == -1` for INT8 and rejects `null` (job 4089027). The exporter
   now writes -1 for per-channel (commit `8b98d7f`); INT8 was re-exported as v2 (job 4089128).
2. **MoE kernel vs. SSSGLU.** The Triton WNA16 MoE kernel does not support Chonk's
   SSSGLU activation (job 4089028). At the pinned commit, the Marlin MoE kernel does
   (`apply_moe_activation_supported`), so INT serving uses `--moe-backend marlin`.
   BF16 keeps `triton`, so the expert kernel is a confounder for performance comparisons.

With those, both artifacts load and generate (jobs 4089366, 4089260). Details are in
[reports/smoke-20261202.json](reports/smoke-20261202.json) and the tested
[loader profile](loader_profile.int-marlin.yaml). Both artifacts are `validated` from
Member 1's side. Remaining: Member 3's formal loading/benchmark acceptance, and
Member 2's rolling-likelihood gate and quality runs.
