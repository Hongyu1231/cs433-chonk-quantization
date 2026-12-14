# Shared interfaces v1

Editor: Member 3. Reviewers: Member 1 for artifacts/quantization and Member 2 for
data/quality semantics. These contracts describe adapters to implement; existing
programs do not yet accept all templates.

Start with [WORKED_HANDOFF.md](WORKED_HANDOFF.md) for a concrete example of the
five member functions, actual workspace file names, and output/result shapes.

## Identities and storage

| Field | Meaning | Owner |
| --- | --- | --- |
| `variant_id` | `native_mixed`, `hf_bf16`, `int8`, or `int4`; scientific variant label | All |
| `artifact_id` | Immutable weights/tokenizer identity; version when either changes | Member 1; Member 2 and Member 3 for BF16 |
| `experiment_id` | Runs with fixed artifact, workload, and conditions; existing field | Executor |
| `run_id` | Unique phase/repetition, e.g. `<experiment_id>-performance-r01` | Executor |
| `repetition` | Repetition within the group, compatible with existing records | Executor |

Keep the native BF16/FP8 reference and HF BF16 control distinct. A shared variant
label does not establish a shared source checkpoint. Example IDs are naming
conventions, not evidence that an artifact or result exists.

- Git: code, sanitized small manifests/configs/plot data, and reports.
- CSCS: weights, scales, complete logs, and raw results in new output directories.
- Copy artifact/profile/config templates into reviewed actual instances. Personal
  settings use existing ignored configuration; templates are not formal-run inputs.

## A: Artifact — Member 1 to Member 2 and Member 3

Use [artifact.template.json](artifact.template.json). One artifact supplies:

1. Identity: artifact/variant IDs, kind (`hf` or `native_megatron`), source revision.
2. Files: checkpoint path, index hash, shard inventory with names/sizes/available hashes, tokenizer identity.
3. Precision: actual storage/activation dtypes, method, granularity/group size,
   scales/zero points, target modules, and exclusions.
4. Calibration: requirement/method, dataset revision/subset/hash, token count, expert coverage.
5. Validation: static/capability status, reports, tested profile hash, producer version/source snapshot.

Use `none` for an actual no-calibration method and `null` for undecided choices.
Verify native expert storage/loading separately from `--dtype bf16`. Assert the
1T-token identity only from evidence. Different loading environments for the same
weights use different profiles/runs, not invented weight identities.

Artifact `status` is `draft` or `validated`, reflecting static, numerical, and
loading acceptance. Capabilities remain independent: validated artifacts do not
automatically support all tasks or have completed formal evaluation.

Member 1 supplies the manifest, recipe, validation record, and CSCS weight path.
Member 3 accepts loading; Member 2 checks source/tokenizer consistency. Renaming
a directory or changing a quantization label is not validation.

## B: Loading — Member 1 and Member 3; consumed by Member 2

Member 3 maintains [loader profile](loader_profile.template.yaml) instances:
backend, container digest/code, quantized-loading options, parallelism, context,
KV/cache policy, and capabilities.

Planned interface:
`member_3_performance.loading.render_model_server(artifact_manifest, loader_profile, output_dir)`.
Return an existing-server script/config for review without submission. Reuse
`inference/chonk_vllm.py` and Spellbook through a thin adapter and keep the execution safety checks.

After loading, save runtime evidence separately: artifact/profile hashes, actual
dtype/kernel, endpoint, served model name, tokenizer/BOS, max context, capabilities.
Endpoints are transient runtime state rather than immutable artifact metadata.

Capabilities use `not_run`, `passed`, or `failed`:

- `generation`: health check and controlled generation pass.
- `tokenized_requests`: token IDs, BOS, and length accounting match the protocol when required.
- `rolling_loglikelihood`: Member 2 verifies token logprobs, masks, and reduction.
- `native_eval`: independent native profile; automatic Megatron support for HF
  INT8/INT4 is outside this contract.

Member 1 owns format/kernel/module correctness; Member 3 owns runtime options and
server lifecycle. If a format requires another backend, create a matched control
and document differences rather than attributing every speed change to quantization.

## C: Quality evaluation — Member 2

Input: artifact manifest, loader profile, and an actual instance of
`member_2_evaluation/quality_config.template.yaml`. The planned
`member_2_evaluation.run_quality.run_quality(...)` reuses `evals/` and returns a new result
directory/manifest path. Verify small-data likelihood through the existing
`/v1/completions` path before formal tasks.

Fix corpus revision/split, samples/token IDs, BOS, context/stride, masks,
denominator, and logarithm base. Compute `loss = sum_nll / scored_tokens` and
`perplexity = exp(loss)` for that corpus/tokenizer. Retain `sum_nll`, `scored_tokens`,
and original task metrics. Preserve word/byte PPL, bits/byte, and accuracy under
their actual names. Keep calibration/evaluation documents disjoint and record checks.

## D: Performance — Member 3

Input: artifact manifest, loader profile, and an actual instance of
`member_3_performance/performance_config.template.yaml`. Reuse plan/orchestrate/summarize.
The current orchestrator accepts only HF BF16. Retain this guard until a tested
integer adapter exists; changing config status alone must not bypass it.

Fix nodes/GPUs/TP/DP/EP, input/output lengths, concurrency, EOS, seeds, caching,
warmup, and repetitions. Quality and performance clients must not interfere on
one server. Both consume the same weights; their datasets may differ, while each
workload stays fixed across its compared variants.

| Metric | Definition |
| --- | --- |
| Output throughput | Completed output tokens / common measured wall interval; input+output throughput separate |
| TTFT / ITL / E2E | ms; population definition, p50/p95/p99, failures, actual token counts |
| GPU memory | Every GPU, timestamp, raw units, polling interval/window; shared and per-repetition peaks separate |
| Weights and KV | Separate when measurable; device-used memory includes preallocated KV |
| `weight_load_seconds` | Independently instrumented/logged loading interval, otherwise null |
| `startup_to_ready_seconds` | Process start to healthy readiness; state download/compilation/cache scope |
| `runtime_seconds` | Formal workload interval; SLURM allocation elapsed separate |
| `model_size_gb` | Unique shards plus scales/zero-points/index bytes / 1e9; excludes tokenizer/cache/optimizer |

## E: Results and report

Executors write; Member 3 joins; Member 2 reviews quality semantics. Reuse
[result_template.json](../result_template.json) and
[results.schema.json](../results.schema.json).
[run_metadata.template.json](run_metadata.template.json) supplies supplemental
fields, not a replacement for required fields. Retain planned/failed status and
evidence; unavailable metrics remain null.

| Existing field | Source |
| --- | --- |
| `model_checkpoint` | `artifact.checkpoint.path` |
| `quantization_format` | `artifact.quantization.format`, checked against actual loading |
| `quantization_granularity` / `calibration_method` | Artifact; actual no-calibration method is `none` |
| `source_git_commit` / `source_snapshot_sha256` | Executing code version/snapshot, not only artifact producer |
| `container_image_digest`, `config_sha256`, `uv_lock_sha256` | Actual environment/configuration, not proposed values |

Retain artifact/variant/run IDs, phase, UTC timestamps, profile/data/config hashes,
actual hardware/software, job ID, repetition, raw source paths/hashes. Write
quality/performance separately and join by artifact. Compare matched configuration
families, without averaging different tasks, lengths, or parallel layouts. Report
repetitions, aggregation, and variability. A median of repetition medians is not
a pooled request percentile.

## Change and handoff log

| Date | Role | Artifact/profile/config or interface version | Receiving role | Checks and open issues |
| --- | --- | --- | --- | --- |
| TODO | TODO | TODO | TODO | TODO |

Handoffs include manifest, recipe/profile, validation report, artifact path, and
limitations. Coordinate breaking changes in the contract, templates, and both
adapters. Retain old artifacts, results, and raw logs.
