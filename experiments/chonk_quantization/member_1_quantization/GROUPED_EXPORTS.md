# Grouped FP8/FP4 export contract

This document is the operational guide for Member 1's grouped float path. It
defines 18 mutually exclusive logical groups and 37 variant identities:

1. baseline-bf16, which preserves every source tensor; and
2. group-fp8 and group-fp4 for every group, where exactly one logical group is
   transformed and every other source tensor is preserved.

The committed configs are planning identities, not evidence that a full Chonk
120B export exists. The current CPU/I/O integration suite uses a tiny synthetic
HF-shaped source. A real source manifest must be inspected before any export.

## Group catalogue

The selector receives the source config's layer_types list. Full-attention
names are selected only on full_attention layers; KDA names are selected only
on linear_attention layers. This matters because both families use the HF
model.layers.L.self_attn namespace. Stored q/k/v projections are separate
source tensors but form one logical qkv group.

| ID | Family | Source leaves selected | Notes |
| --- | --- | --- | --- |
| moe_shared_input | moe | mlp.shared_experts.gate_up_proj, gate_proj, up_proj | Shared gate/up input. |
| moe_shared_output | moe | mlp.shared_experts.down_proj | Shared down projection. |
| moe_router | moe | mlp.gate | Exact gate only; mlp.gate.qb_beta is excluded. |
| moe_latent_down | moe | mlp.latent_down_proj | Latent down projection. |
| moe_expert_input | moe | mlp.experts.N.gate_up_proj, gate_proj, up_proj | Per-expert gate/up; N is numeric. |
| moe_expert_output | moe | mlp.experts.N.down_proj | Per-expert down projection. |
| moe_latent_up | moe | mlp.latent_up_proj | Latent up projection. |
| attention_qkv | attention | self_attn.q_proj, k_proj, v_proj | Full-attention Q/K/V logical group; runtime fusion is separate. |
| attention_output | attention | self_attn.o_proj | Full-attention output projection. |
| attention_gate | attention | self_attn.g_proj | Full-attention output gate. |
| kda_qkv | kda | self_attn.q_proj, k_proj, v_proj | KDA Q/K/V; same leaves as attention_qkv, routed by layer_types. |
| kda_beta | kda | self_attn.b_proj | KDA beta projection. |
| kda_decay_input | kda | self_attn.f_a_proj | KDA decay input factor f_a. |
| kda_decay_output | kda | self_attn.f_b_proj | KDA decay output factor f_b. |
| kda_gate_input | kda | self_attn.g_a_proj | KDA output-gate input factor g_a. |
| kda_gate_output | kda | self_attn.g_b_proj | KDA output-gate output factor g_b. |
| kda_output | kda | self_attn.o_proj | KDA output projection; schedule separates it from attention_output. |
| kda_convolution | kda | self_attn.q_conv1d, k_conv1d, v_conv1d | One logical convolution group; all three leaves change together. |

Only tensor names ending in .weight are candidates. Biases, norm weights,
vectors, router qb_beta, embeddings, lm_head, and other unmatched tensors are
preserved. The selector rejects an unknown layer type, a missing schedule, or a
layer index outside the schedule.

## Format and status semantics

| Precision ID | Stored representation | Scale representation | Activation field |
| --- | --- | --- | --- |
| bf16 | source BF16 | none | bfloat16 requested |
| fp8 | E4M3FN, 128x128 block scaling | FP32 | bfloat16 requested |
| fp4 | MXFP4 E2M1, groups of 32 | E8M0 | bfloat16 requested |

The low-precision formats are selected encodings. The current code does not
claim runtime kernel compatibility, model loading, generation, or quality.
Every committed spec starts with status unverified. Static validation can
change a report to passed without changing the artifact's runtime status.
Expert gate/up and down projections remain separate logical groups even when a
runtime grouped-GEMM path fuses them. Router behavior and KDA gate behavior are
also runtime-specific and are not established by a static export.
Member 3 must perform the framework/container check before runtime
capabilities are recorded. Member 2 owns quality and rolling likelihood.

## Source requirements

The source manifest must describe an unquantized HF checkpoint and point to a
complete local source directory. Its config must include:

- layer_types with one entry per layer;
- full_attention or linear_attention values matching the Chonk architecture;
- tensor index and shard headers that agree exactly; and
- all 18 groups, unless a deliberate header-only diagnostic passes
  require_all_groups=False.

The committed example
../team/examples/source_artifact.example.json is a schema example only. It
contains placeholder paths and must not be passed to an export command as if it
were a checkpoint.

## Pipeline

### 1. Header-only plan

The plan reads source metadata and headers, not model payloads:

~~~bash
python -m experiments.chonk_quantization.member_1_quantization.export_grouped plan \
  --source-manifest /path/to/real/source-manifest.json \
  --output-dir /same-filesystem/work/plan
~~~

Review export-plan.json for group counts, source bytes, projected FP8/FP4
bytes, and the required 37 configuration count. A plan is not an export.

### 2. Immutable bank

Build the bank once after the plan is reviewed:

~~~bash
python -m experiments.chonk_quantization.member_1_quantization.export_grouped bank \
  --source-manifest /path/to/real/source-manifest.json \
  --output-dir /same-filesystem/work/bank \
  --workers 16
~~~

The bank contains one preserved partition plus group partitions. It never
modifies the source. Bank and artifact output should share a filesystem so
unchanged partitions can be hard-linked. Keep the bank immutable after the
first export.

### 3. One variant or the full sweep

One variant:

~~~bash
python -m experiments.chonk_quantization.member_1_quantization.export_grouped export \
  --bank-manifest /same-filesystem/work/bank/bank.json \
  --output-dir /same-filesystem/work/artifacts/kda_qkv-fp8 \
  --group kda_qkv \
  --precision fp8 \
  --workers 16 \
  --link-mode hardlink
~~~

All 37 identities:

~~~bash
python -m experiments.chonk_quantization.member_1_quantization.run_grouped_export \
  --bank-manifest /same-filesystem/work/bank/bank.json \
  --output-root /same-filesystem/work/artifacts \
  --workers 16 \
  --samples 16 \
  --link-mode hardlink
~~~

Use --variants followed by explicit IDs to run a subset. The sweep writes
sweep-status.json and refuses to reuse a completed output whose bank or
exporter hash changed.

### 4. Static validation

Validate one artifact without loading a language model:

~~~bash
python -m experiments.chonk_quantization.member_1_quantization.validate_float_checkpoint \
  --artifact-manifest /same-filesystem/work/artifacts/kda_qkv-fp8/artifact.json \
  --output-dir /same-filesystem/work/artifacts/kda_qkv-fp8/validation-rerun \
  --samples 0 \
  --verify-shared-hashes
~~~

The validator checks exact tensor coverage, one changed group, metadata,
shard/index consistency, quantized hashes, hard-link identity, sampled
encoding, and preserved bytes. It does not load vLLM, Megatron, Transformer
Engine, or a GPU kernel.

## Output contract

~~~text
<work>/
├── plan/export-plan.json
├── bank/
│   ├── bank.json
│   ├── bank-preserved-*.safetensors
│   └── bank-<group>-*.safetensors
└── artifacts/
    ├── sweep-status.json
    └── <variant-id>/
        ├── weights/
        │   ├── config.json
        │   ├── model.safetensors.index.json
        │   └── *.safetensors
        ├── inventory.json
        ├── artifact.json
        └── validation/validation-report.json
~~~

Unchanged groups are linked to bank files by default. The selected group has
new FP8 or FP4 tensors and format-specific scales. The baseline links all
source partitions and does not create a low-precision representation.

## Handoff and acceptance

KDA convolution payloads use the explicitly recorded `flattened_rows_v1`
matrix view of the original 3D kernels. They require a custom loader/reshape
adapter; compressed-tensors' standard Linear compressor is not a Conv1d
implementation. Independent routed-expert input/output and router precision
also require the loader changes listed in each artifact's compatibility field.

Member 1's static acceptance package for each variant consists of:

- variant ID and immutable artifact manifest;
- source manifest, bank manifest, exporter, and validation hashes;
- target group and exact selected tensor names;
- format, scale, requested activation dtype, and storage accounting;
- static validation report and sampled numerical evidence; and
- explicit runtime capabilities marked not_run.

Member 3 then checks framework loading, actual activation dtype, kernel/backend
selection, generation, throughput, latency, and GPU memory. Member 2 uses the
same artifact ID and tokenizer identity for loss, perplexity, and quality
tests. No artifact is called runtime-validated until those checks are complete.

## Historical integer path

The existing INT8/INT4 recipes, RTN exporter, manifests, and reports remain
historical legacy material. They are not part of this 18-group FP8/FP4 matrix,
and they must not be counted among the 37 grouped variants. The grouped
workflow does not make a new claim about those older artifacts.

No source checkpoint, bank, artifact directory, credentials, or private key
belongs in Git. Cluster execution uses the Slurm wrapper below; this section
describes the code path only.

## Checked evidence and cluster execution

The [real source inspection](reports/grouped-source-inspection-20261203.json)
found all 18 groups: 30,613 target tensors out of 30,978 source tensors, with
no selected dtype/shape errors. It read headers only. The shared bank plus all
36 compressed groups is estimated at 379,709,838,112 tensor bytes, excluding
headers and tokenizer/text copies.

The [local validation record](reports/grouped-code-validation-20261203.json)
records 45 passing tests, all 37 synthetic exports, and native Torch,
compressed-tensors, and safetensors format checks. These are CPU/code results.

**Full export done (2026-12-03):** job 4100687 (`debug`, 23 min) built the bank and
exported and statically validated all 37 variants on CSCS. Results, artifact IDs and loader
status per variant are in [reports/grouped-export-20261203.md](reports/grouped-export-20261203.md).
**Runtime smoke done (2026-12-04):** all 37 load in vLLM and generate, 15 natively and 22 through a
dequantize-on-load adapter; see [reports/grouped-smoke-20261204.md](reports/grouped-smoke-20261204.md).

`export_grouped.sbatch` is the reviewable operational wrapper: one exclusive
GH200 node on `preemptable`, at most two hours, CPU/I/O export only. Set
`SOURCE_MANIFEST`, `EXPORT_ROOT`, `SOURCE_ARCHIVE`, `PRODUCER_GIT_COMMIT`, and
`SOURCE_SNAPSHOT_SHA256` explicitly. It checks the uploaded Git archive and
extracted code, runs the tiny format checks inside the pinned serving image,
checks source/bank identity and free space, then exports and statically validates
the 37 variants.
