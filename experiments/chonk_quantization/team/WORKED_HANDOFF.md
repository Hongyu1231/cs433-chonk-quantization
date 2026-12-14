# Worked handoff: what each member reads and writes

This is an implementation guide, not a working model run. The Python entry points
below currently show help and fail clearly as incomplete templates. None submits jobs.
All commands run from the repository root with the locked project environment.

## 1. Member 1 receives the source and publishes an artifact

Read `team/examples/source_artifact.example.json` to understand the input shape.
It is a draft example with placeholder paths, not the manifest used by the completed run.
Use `team/artifact.template.json` to create a real reviewed source manifest on CSCS.

Implement this stable function in `member_1_quantization/export_checkpoint.py`:

```python
def export_checkpoint(source_manifest: Path, recipe: Path, output_dir: Path) -> Path:
    # Call the selected framework's exporter.
    # Return the new output_dir / "artifact.json" path.
    ...
```

The input recipe is `member_1_quantization/recipe.int8.yaml` or `recipe.int4.yaml`.
These files are already created for editing; unknown choices remain null.

The output bundle is external, for example:

```text
<CSCS_ARTIFACT_ROOT>/<artifact_id>/
  artifact.json              # immutable identity, metadata, paths, hashes
  recipe.yaml                # exact recipe that was executed
  weights/                   # index, shards, scale and zero-point data
  validation.json            # checks and links to raw evidence
```

Use a new output directory. Preserve the source. Validate static/numerical
correctness with `validate_checkpoint.py`; coordinate full loading with Member 3.
Deliver the manifest, recipe, evidence, path, and known limitations to both consumers.

## 2. The shared manifest is the model interface

The following is a deliberately incomplete excerpt, not a second schema:

```json
{
  "schema_version": 1,
  "status": "draft",
  "artifact_id": "EXAMPLE-int8-v1",
  "variant_id": "int8",
  "artifact_kind": "hf",
  "checkpoint": {"path": "REPLACE_WITH_CSCS_PATH", "index_sha256": null},
  "tokenizer": {"path": "REPLACE_WITH_TOKENIZER_PATH", "sha256": null},
  "quantization": {"format": null, "method": null, "activation_dtype": null},
  "validation": {"generation": "not_run", "rolling_loglikelihood": "not_run"}
}
```

The complete field list is in [artifact.template.json](artifact.template.json).
Member 1 fills quantization/source facts. Member 3 verifies loaded precision and
generation; Member 2 verifies token likelihood. Update evidence/capability metadata
with versioned records, retaining weight identity when the weights/tokenizer do not change.

## 3. Member 3 supplies loading and serving

Edit `member_3_performance/loader_profile.yaml`: image digest, actual loader options,
context, TP/DP/EP, KV/cache, and supported capabilities. The draft copy is not enabled.

Implement `member_3_performance/loading.py`:

```python
def render_model_server(artifact_manifest: Path, loader_profile: Path,
                        output_dir: Path) -> Path:
    # Reuse inference/chonk_vllm.py and Spellbook.
    # Return a reviewable server script/config; rendering never submits work.
    ...
```

After a launch, provide Member 2 with the actual artifact/profile
hashes, endpoint, tokenizer/BOS policy, context, and capability evidence. An endpoint
is temporary runtime information, not part of immutable weight identity.

## 4. Member 2 runs the fixed quality protocol

Implement `member_2_evaluation/run_quality.py`:

```python
def run_quality(artifact_manifest: Path, loader_profile: Path,
                evaluation_config: Path, output_dir: Path) -> Path:
    # Reuse evals/chonk_vllm.py and evals/main.py.
    # Return a new quality result manifest path, retaining raw harness files.
    ...
```

Edit `quality_protocol.v1.yaml` once for the comparison family. Reuse its dataset,
tokenizer, BOS, context/stride, masks, and reduction across variants. First complete
`acceptance_checklist.md` on a small likelihood case. Generation alone is insufficient.

Write `quality.json` using the existing [result template](../result_template.json)
plus shared identity fields and `sum_nll`, `scored_tokens`, `native_task_metrics`.
Only verified natural-log token NLL can populate loss/PPL. Otherwise keep them null.

## 5. Member 3 runs the fixed performance protocol

Implement `member_3_performance/run_performance.py`:

```python
def run_performance(artifact_manifest: Path, loader_profile: Path,
                    performance_config: Path, output_dir: Path) -> Path:
    # Call ../benchmarking/plan.py, orchestrate.py, and summarize.py.
    # Return the performance result manifest path; retain all raw evidence.
    ...
```

The configuration is `member_3_performance/performance_protocol.v1.yaml`.
The existing engine remains HF-BF16-only until a tested quantized adapter exists.
Separate quality and performance traffic in time; development can proceed in parallel.

Write `performance.json` using the existing result template plus artifact/run IDs,
ITL, timing scopes, and GPU-memory scope. Raw vLLM JSON remains the measurement source.

## 6. Common result identity

Both outputs add these fields to the existing result record:

```json
{
  "experiment_id": "EXAMPLE-int8-fixed-protocol",
  "artifact_id": "EXAMPLE-int8-v1",
  "variant_id": "int8",
  "run_id": "EXAMPLE-int8-fixed-protocol-quality-r01",
  "phase": "quality",
  "repetition": 1,
  "loss": null,
  "perplexity": null
}
```

The performance record uses `phase: performance` and its own unique run ID while
retaining the same artifact ID. These examples contain no measured results.
Join by artifact identity and compare only matched protocols/backends. Report
chapters stay in `report/`, with one editor per section.

## Local help commands

```bash
python -m experiments.chonk_quantization.member_1_quantization.export_checkpoint --help
python -m experiments.chonk_quantization.member_1_quantization.validate_checkpoint --help
python -m experiments.chonk_quantization.member_2_evaluation.run_quality --help
python -m experiments.chonk_quantization.member_3_performance.loading --help
python -m experiments.chonk_quantization.member_3_performance.run_performance --help
```

Help is safe and implemented. Actual execution is a member deliverable. A filled
template, changed label, or successful help command is not a completed experiment.
