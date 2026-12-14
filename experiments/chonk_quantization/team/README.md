# Team responsibilities, deliverables, and dependencies

Use **Member 1**, **Member 2**, and **Member 3** as role labels until individual
assignments are finalized. Paths below are relative to `experiments/chonk_quantization/`.
`null`, TODO, and `REPLACE_...` mean undecided or unfinished, not implemented or verified.

| Role | Research responsibility | Suggested working branch |
| --- | --- | --- |
| Member 1: Quantization and artifacts | Produce correct, loadable INT8/INT4 weights | `experiment/int8`, `experiment/int4` |
| Member 2: Quality evaluation | Measure loss, perplexity, and task-score changes | `experiment/baseline` |
| Member 3: Runtime and performance | Measure throughput, latency, memory, and startup costs reproducibly | `experiment/benchmark` |

Member 3's research deliverable includes measurement design, experimental results,
and analysis in addition to environment setup. This plan does not switch branches.

Start implementation in the named directories:
[Member 1](../member_1_quantization/README.md),
[Member 2](../member_2_evaluation/README.md),
[Member 3](../member_3_performance/README.md).
The [worked handoff](WORKED_HANDOFF.md) shows input/output JSON, function signatures,
editable configuration names, and the order in which the members exchange files.

## Current evidence

- An HF BF16 performance control is complete; see the [run report](../../../docs/benchmark_2026-11-19.md).
- INT8 and INT4 artifacts are exported, validated, and load in vLLM (`--moe-backend marlin`);
  see the [Member 1 handoff](MEMBER1_HANDOFF.md). Their quality and performance measurements are unfinished.
- HF BF16 quality evaluation and the native mixed-precision reference remain unfinished.
- The target 1T-token checkpoint identity and native FP8 expert storage/loading remain unverified.
- `configs/baseline.yaml` describes the native reference; `hf_bf16_control.yaml` describes
  the HF BF16 control. Keep these identities separate.
- The member-facing function boundaries are explicit implementation templates. They fail as
  unimplemented; they do not provide working quantization or quality adapters.

## File ownership

| File or directory | Primary owner | Required content or evidence |
| --- | --- | --- |
| `member_1_quantization/method_selection.md`, `quantization_support.md` | Member 1 | Method, format, target modules, and Chonk/MoE kernel compatibility evidence |
| Copies of `member_1_quantization/recipe.template.yaml` | Member 1 | Per-bit-width method, granularity, activation dtype, calibration, and expert coverage |
| `member_1_quantization/export_checkpoint.py` | Member 1 | Export through a validated framework and write the artifact manifest; reuse existing infrastructure |
| `member_1_quantization/validate_checkpoint.py` | Member 1; Member 3 supports full loading | Shard/scale/shape checks, small numerical comparisons, and validation reports |
| `configs/int8.yaml`, `configs/int4.yaml` | Member 1; Member 3 reviews runtime fields | Validated formats/module scope; enable only after a tested compatible adapter exists |
| Instances of `team/artifact.template.json` | Member 1 for quantized artifacts; Member 2 and Member 3 for BF16 | Immutable weights, source, tokenizer, quantization, and verification identities |
| `member_2_evaluation/dataset_protocol.md`, copies of `quality_config.template.yaml` | Member 2 | Dataset version, samples, tokenization, BOS, masks, windows, and reduction |
| `member_2_evaluation/run_quality.py` | Member 2 | Thin adapter over `evals/`, raw task outputs, and verified likelihood/loss/PPL semantics |
| `native_eval.py`, `configs/baseline.yaml` | Member 2; Member 3 reviews resources | Quality reference for the confirmed native checkpoint, separate from HF |
| `member_3_performance/loading.py`, copies of `team/loader_profile.template.yaml` | Member 3; Member 1 reviews quantized loading | Render the existing server from the artifact/profile and record actual loading behavior |
| `member_3_performance/run_performance.py`, `loader_profile.yaml`, `performance_protocol.v1.yaml` | Member 3 | Implement the member-facing adapter and fill the already-created draft configurations |
| `benchmarking/plan.py`, `orchestrate.py`, `summarize.py` | Member 3 | Extend the existing performance workflow with ITL, separate timings, and quantized adapters |
| Copies of `member_3_performance/performance_config.template.yaml` | Member 3 | Fixed workload, hardware/parallelism, caching, warmup, repetitions, and memory scope |
| Instances of `team/run_metadata.template.json`, result aggregation tools | Member 3; Member 2 reviews quality fields | Join results by identity and retain raw sources, hashes, runtime versions, and job IDs |
| `team/INTERFACES.md`, existing result schema | Member 3 edits; all review | Coordinate shared field changes with consumers |
| `report/` | Section owners below | Methods, setup, results, discussion, and supporting evidence |

Detailed instructions: [Member 1](../member_1_quantization/README.md),
[Member 2](../member_2_evaluation/README.md), [Member 3](../member_3_performance/README.md),
[interfaces](INTERFACES.md), and [report templates](../report/README.md).

## Deliverable packages and acceptance

| Package | Owner | Contents | Acceptance |
| --- | --- | --- | --- |
| D0: Shared inputs | Member 2 confirms identity; Member 3 pins runtime; all review | BF16 manifest, tokenizer, container, interface version | Record unresolved native precision/training-token identity as unknown |
| D1: Quantization feasibility | Member 1; Member 3 supports loading | Method decision, representative layer/MoE kernel tests, numerical/format evidence | Verify effective quantization and computation, beyond filenames or generation alone |
| D2: Quantized artifacts | Member 1 | Weight path, manifest, recipe, static/numerical validation per bit width | Member 3 accepts loading; Member 2 checks source/tokenizer |
| D3: Quality workflow | Member 2 | Small likelihood test, fixed data config, BF16 results, reusable entry point | Verify token NLL/count semantics before the full corpus |
| D4: Performance workflow | Member 3 | BF16 raw results, fixed config, logs, metric definitions | Repetitions/configs/hashes retained; completed BF16 run counts toward this package |
| D5: Final variant results | Member 2 for quality; Member 3 for performance | Quality/performance records for the same `artifact_id` | Matched settings within each workload family, evidence, and joinable identities |
| D6: Report and reproduction | Each section owner; Member 3 integrates | Report, plot inputs/scripts, sources, reproduction commands, contribution statement | All review numbers, limitations, and failed attempts |

## Dependencies

```mermaid
flowchart TD
    D0[Shared HF BF16 manifest and interfaces D0]
    D0 --> Q[Member 1: method and small compatibility tests D1]
    D0 --> E[Member 2: fixed data and BF16 quality workflow D3]
    D0 --> P[Member 3: BF16 performance and loading profiles D4]
    Q --> A[Member 1: INT8 or INT4 artifact D2]
    A --> L[Member 1 and Member 3: full loading acceptance]
    L --> EQ[Member 2: variant quality evaluation]
    E --> EQ
    L --> PP[Member 3: variant performance benchmark]
    P --> PP
    EQ --> J[Join results by artifact_id D5]
    PP --> J
    J --> R[Write sections and integrate report D6]
    N[Confirm native checkpoint and 1T identity in parallel] --> NE[Member 2: separately labeled native reference]
    NE --> R
```

- Member 2 and Member 3 start with BF16 without waiting for full quantized artifacts.
- Deliver INT8 and INT4 independently; each advances when its own gate passes.
- Quantized quality evaluation needs the artifact and verified likelihood support.
  Performance needs verified loading/generation. Generation does not establish rolling likelihood.
- Separate quality and performance workloads in time on a shared server/node.
  Development and report drafts can proceed in parallel.
- Publish new identities/versions when weights, tokenizer, target modules, format,
  or relevant loading settings change. Rerun affected measurements; retain old results.
- Member 3 coordinates resources/job order. Templates only render scripts;
  they never submit cluster jobs.

## Getting started

1. All members confirm D0 and `INTERFACES.md`. Member 2 and Member 3 populate the
   BF16 manifest from verified evidence. Keep role labels until assignments are finalized.
2. Member 1 completes `method_selection.md`, tests a representative MoE path in
   the pinned environment, and produces the D1 feasibility decision.
3. Member 2 fills `dataset_protocol.md` and quality config, verifies small-data
   rolling likelihood/reduction with existing Paloma/Uncheatable paths, and establishes BF16 quality.
4. Member 3 organizes BF16 performance evidence, fills loading/performance profiles,
   and implements quantized-argument mapping and separate timings.
5. Implement and review the minimum adapters alongside capability testing.
   Record unsupported kernels/formats or scoring capabilities and agree on the
   experimental scope using that evidence.

## Report ownership

| File | Primary editor | Required content |
| --- | --- | --- |
| `report/00_abstract.md` | Member 3 writes last; Member 1 and Member 2 review | Problem, methods, verified findings, limitations |
| `report/01_introduction.md` | Member 2 | Research questions, motivation, related work, contributions |
| `report/02_methods.md` | Member 1 | Actual precision, quantization method/scope, calibration, format, correctness |
| `report/03_experimental_setup.md` | Member 3 | Hardware, software, identity, workloads, controls, reproduction |
| `report/04_quality_results.md` | Member 2 | Data/scoring protocol, loss/PPL/task metrics, degradation, uncertainty |
| `report/05_performance_results.md` | Member 3 | Throughput, latency, memory, startup, storage, variability |
| `report/06_discussion_conclusion.md` | Member 2 edits; all contribute | Tradeoffs, failures, limitations, conclusions, contributions |
| `report/references.bib` | Member 2 maintains; all supply sources | Methods, frameworks, datasets, model sources actually cited |

Each member supplies plot inputs and generation methods. Member 3 assembles
sections and checks identities, units, and references. Each member remains
responsible for their experiments and text. Apply the confirmed course format.
