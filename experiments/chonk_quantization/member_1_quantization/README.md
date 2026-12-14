# Member 1: grouped floating-point weight variants

> **Status 2026-12-03:** all 37 variants are exported on CSCS and passed static
> validation (job 4100687). See [reports/grouped-export-20261203.md](reports/grouped-export-20261203.md).
> **2026-12-04:** all 37 load in vLLM and generate (15 natively, 22 via a dequantize-on-load adapter);
> see [reports/grouped-smoke-20261204.md](reports/grouped-smoke-20261204.md). Quality runs (Member 2) and real
> quantized loaders for memory and speed (Member 3) are still open.

This directory contains Member 1's CPU/I/O export and static-validation path for
the confirmed 37-variant matrix:

- one unchanged HF BF16 baseline; and
- one FP8 and one FP4 candidate for each of the 18 canonical weight groups.

The 37 configurations are small declarative specs. They do not claim that a
full Chonk 120B checkpoint has been exported or that the pinned runtime can
load any low-precision variant. The current end-to-end tests use a tiny
synthetic HF-shaped source and verify metadata, storage sharing, exact
one-group coverage, and sampled numerical encoding only.

Read GROUPED_EXPORTS.md for the complete workflow and group table.

## Format contract

| Variant | Stored weights | Scales | Activations | Runtime status |
| --- | --- | --- | --- | --- |
| baseline-bf16 | source BF16 | none | BF16 requested | unverified |
| <group>-fp8 | FP8 E4M3FN, 128x128 blocks | FP32 | BF16 requested | unverified |
| <group>-fp4 | MXFP4 E2M1, groups of 32 | E8M0 | BF16 requested | unverified |

The FP8 and FP4 formats are selected implementation contracts, not evidence of
kernel support. Runtime activation dtype, loader support, fused expert/KDA
paths, and generation remain unverified until Member 3 performs a
container check. Member 2 owns quality and likelihood measurements.

## Start here

1. Read GROUPED_EXPORTS.md, then inspect the shared selector at
   ../weight_groups.py.
2. Confirm the real source manifest and checkpoint directory. The committed
   example at ../team/examples/source_artifact.example.json is a contract
   placeholder and is intentionally not runnable.
3. Run a header-only plan against the reviewed source manifest.
4. Build one immutable shared bank on the same filesystem as the planned
   outputs. Hard links are the default for unchanged groups.
5. Run the grouped sweep or select a subset of the 37 variant IDs.
6. Inspect each static validation report. Do not relabel unverified as
   runtime-validated.

## Active files

| File | Responsibility |
| --- | --- |
| ../weight_groups.py | Frozen 18-group catalogue and schedule-aware HF tensor selector. |
| ../configs/grouped_fp/ | Baseline plus 36 fixed FP8/FP4 specs, all tied to base-iter-0059604. |
| weight_bank.py | Header inspection and one-time source partition into 18 groups plus preserved tensors. |
| export_grouped.py | list, header-only plan, bank, and one-variant export commands. |
| run_grouped_export.py | Sweeps the 37 identities and records resumable status. |
| float_formats.py / float_metadata.py | CPU format encoding and HF quantization metadata. |
| validate_float_checkpoint.py | Static layout, coverage, hash, hard-link, and sampled numerical checks. |

The older export_checkpoint.py, validate_checkpoint.py, rtn.py, and
recipe.int8.yaml/recipe.int4.yaml files document the historical INT8/INT4
path. They are retained for provenance and are outside this grouped FP8/FP4
matrix. Do not mix their manifests or recipes with the grouped-float exporter.

## Concrete commands

Use a real source manifest and output directories on the same filesystem. The
paths below are placeholders; replace them after the source has been reviewed.

~~~bash
SOURCE_MANIFEST=/path/to/real/chonk-base-0059604-source-manifest.json
WORK_ROOT=/same-filesystem/chonk-grouped-float-0059604

python -m experiments.chonk_quantization.member_1_quantization.export_grouped list

python -m experiments.chonk_quantization.member_1_quantization.export_grouped plan \
  --source-manifest "$SOURCE_MANIFEST" \
  --output-dir "$WORK_ROOT/plan"

python -m experiments.chonk_quantization.member_1_quantization.export_grouped bank \
  --source-manifest "$SOURCE_MANIFEST" \
  --output-dir "$WORK_ROOT/bank" \
  --workers 16

python -m experiments.chonk_quantization.member_1_quantization.run_grouped_export \
  --bank-manifest "$WORK_ROOT/bank/bank.json" \
  --output-root "$WORK_ROOT/artifacts" \
  --workers 16 \
  --samples 16 \
  --link-mode hardlink
~~~

To export only selected variants, pass IDs after --variants, for example:

~~~bash
python -m experiments.chonk_quantization.member_1_quantization.run_grouped_export \
  --bank-manifest "$WORK_ROOT/bank/bank.json" \
  --output-root "$WORK_ROOT/artifacts" \
  --variants baseline-bf16 attention_qkv-fp8 kda_convolution-fp4
~~~

To re-check one completed artifact without a model load:

~~~bash
python -m experiments.chonk_quantization.member_1_quantization.validate_float_checkpoint \
  --artifact-manifest "$WORK_ROOT/artifacts/attention_qkv-fp8/artifact.json" \
  --output-dir "$WORK_ROOT/artifacts/attention_qkv-fp8/validation-rerun" \
  --samples 0 \
  --verify-shared-hashes
~~~

The public functions used by these commands are:

~~~python
inspect_source(source_manifest, require_all_groups=True)
build_bank(source_manifest, output_dir, workers=1)
export_variant(bank_manifest, output_dir, group_id, precision, workers=1,
               link_mode="hardlink")
validate_float_checkpoint(artifact_manifest, output_dir, samples=16,
                          verify_shared_hashes=False)
~~~

There is no implicit job submission in these commands. Cluster wrappers, when
used, must preserve the same source, bank,
and output identities.

## Storage and output layout

The bank partitions each source shard once into group-specific and preserved
files. Each low-precision artifact hard-links every unchanged bank file and
writes only the selected group's transformed files. This avoids creating 36
full copies of the source checkpoint. Hard links require the bank and artifact
root to be on one filesystem; use symlink mode only when that policy is
explicitly accepted.

~~~text
<work-root>/
├── plan/
│   └── export-plan.json
├── bank/
│   ├── bank.json
│   ├── bank-moe_shared_input-*.safetensors
│   ├── bank-attention_qkv-*.safetensors
│   ├── bank-kda_convolution-*.safetensors
│   └── ...
└── artifacts/
    ├── sweep-status.json
    ├── baseline-bf16/
    │   ├── weights/
    │   ├── artifact.json
    │   └── validation/validation-report.json
    ├── attention_qkv-fp8/
    │   ├── weights/
    │   ├── artifact.json
    │   └── validation/validation-report.json
    └── ...
~~~

Every grouped artifact has exactly one changed group. Its manifest remains
status unverified; a static pass means that the files, metadata, hashes,
preserved bytes, and sampled encoding are internally consistent. It does not
mean that vLLM, Megatron, Transformer Engine, or a GPU kernel can load it.

## Handoff

Member 1 supplies Member 3 with the artifact manifest, validation report,
source/bank hashes, format metadata, target group, loader constraints, and
known fused-path caveats. Member 3 checks actual model loading, runtime BF16
activations, kernel selection, generation, throughput, latency, and memory.

Member 1 supplies Member 2 with the same artifact ID and tokenizer identity,
source revision, static validation result, changed-group identity, and the
explicit statement that rolling likelihood and quality are not_run. Member 2
owns loss, perplexity, and quality comparisons.

No credentials, private keys, model weights, raw logs, or personal storage
paths belong in Git. Large artifacts remain in project storage on the cluster; repository
metadata must stay sanitized and reproducible.
