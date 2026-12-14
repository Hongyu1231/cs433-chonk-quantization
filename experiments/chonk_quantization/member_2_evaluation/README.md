# Member 2 Chonk 120B quality evaluation

The workflow scores the grouped BF16 reference plus 18 FP8 (E4M3FN) and 18
MXFP4 (E2M1) variants. It uses Member 1's shared artifacts and native or
dequantize-on-load vLLM loaders. See the [artifact handoff](../team/MEMBER1_GROUPED_HANDOFF.md)
and [dataset protocol](dataset_protocol.md).

The [quality report](../report/04_quality_results.md) contains the completed
37-model WikiText-2 comparison, with the full results table and sensitivity map.

## 1. Freeze inputs locally

Run from the repository root with Python 3.11+, PyYAML and PyArrow. Matplotlib
is needed for the plot. The cluster image already supplies vLLM and the tokenizer runtime.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install PyYAML==6.0.3 PyArrow==20.0.0 tokenizers==0.22.2 'matplotlib>=3.8,<4'
export QMOD=experiments.chonk_quantization.member_2_evaluation
export QDIR=experiments/chonk_quantization/member_2_evaluation
python -m unittest tests.test_member2_quality
bash -n "$QDIR/quality.sbatch"
python -m "$QMOD.quality_matrix" plan

export QINPUT=experiments/chonk_quantization/results/quality-wikitext2-v1
shard=/tmp/wikitext2-validation-b08601e.parquet
curl --fail --location --output "$shard" \
  'https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/validation-00000-of-00001.parquet'
python -m "$QMOD.quality_data" "$shard" "$QINPUT"
```

The freezer requires a new output directory and checks the downloaded shard
SHA256 before writing the 60-article corpus. For an optional smaller BF16
pilot, call the freezer with `--pilot-documents 2` and a separate output and
results root. The official run uses the full corpus above.

## Transfer to Clariden

Use a checkout at commit `1c8fa87586832757b4154931981b258adc402716` on Clariden
with the Member 2 patch applied. From the local checkout, copy the frozen
directory into its counterpart under the remote checkout. This example assumes
the remote checkout is at `~/src/apertus2_experiments_cs433`.

```bash
scp -r "$QINPUT" clariden:~/src/apertus2_experiments_cs433/experiments/chonk_quantization/results/
```

## 2. Verify the Clariden inputs

Run from the transferred repository root on the login node with Python 3.11+
using absolute paths
in the exported variables. Substitute your account, partition and desired
scratch directory. Check your SLURM association before requesting resources.

```bash
sacctmgr -nP show assoc user="$USER" format=Account,Partition,QOS
export ACCOUNT=infra01
export PARTITION=normal
export GROUPED_ROOT=/capstor/store/cscs/swissai/infra01/users/hongyuchen/cs433/chonk_quantization/grouped-fp-20261203-v1
export ARTIFACT_ROOT="$GROUPED_ROOT/artifacts"
export DEQUANT_VIEWS="$GROUPED_ROOT/runtime-views"
export QDIR=experiments/chonk_quantization/member_2_evaluation
export QMOD=experiments.chonk_quantization.member_2_evaluation
export QUALITY_CONFIG="$PWD/experiments/chonk_quantization/results/quality-wikitext2-v1/quality_config.json"
export QUALITY_RESULTS="$SCRATCH/tmp/chonk-quality/wikitext2-validation-v1"
python -m "$QMOD.quality_matrix" verify --artifacts "$ARTIFACT_ROOT" \
  --views "$DEQUANT_VIEWS" --config "$QUALITY_CONFIG"
sbatch --test-only --account="$ACCOUNT" --partition="$PARTITION" "$QDIR/quality.sbatch"
```

The read-only `verify` subcommand checks all 37 manifests, checkpoint index
and tokenizer files, and the runtime view wiring. The scheduler test checks
resource eligibility. The BF16 job tests the actual likelihood endpoint.
The job uses the pinned [Apertus2 container](../../../inference/vllm-apertus2.toml)
and the four-GPU server configuration from the grouped smoke run.

## 3. Run BF16, then the FP8/MXFP4 array

Submit BF16 alone first and review its SLURM state, the passing
acceptance probe, and the 264,526 scored tokens in its completed `quality.json`.
Measure the runtime of that job before reserving the 36-variant allocation.

```bash
baseline_job=$(sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" "$QDIR/quality.sbatch")
sacct -j "${baseline_job%%;*}" --format=JobID,State,Elapsed,ExitCode
```

Once the baseline succeeds, submit the array. The percent limit is the
maximum number of simultaneous one-node jobs. Adjust it and the per-job time
limit to match your allocation.

```bash
sbatch --account="$ACCOUNT" --partition="$PARTITION" \
  --array=1-36%2 --dependency="afterok:${baseline_job%%;*}" "$QDIR/quality.sbatch"
```

Every array task requires the completed BF16 result from the same frozen config,
weight bank and software. Retry failed array indices with `--array=<indices>`.
Completed matching variants are reused. For each attempt, the runner keeps
`loader_profile.json`, `server.log`, and the `quality/` subdirectory containing
the tokenizer probe, endpoint acceptance, compressed raw windows, and
normalized metrics. The canonical `$QUALITY_RESULTS/<variant>/quality.json`
appears after validation and records the scored-token count, dataset, checkpoint
hashes, runtime, quantization format and loader mode.

To score an endpoint you already run yourself, use
`python -m "$QMOD.run_quality" --artifact-manifest <artifact.json> --loader-profile
<loader_profile.json> --evaluation-config <quality_config.json> --output-dir <new-directory>`.
Use a loader profile produced by the matrix runner for the same model directory,
model alias, runtime and reachable endpoint.

## 4. Produce sensitivity tables and plots

```bash
python -m "$QMOD.summarize_quality" "$QUALITY_RESULTS" "${QUALITY_RESULTS}-summary"
```

This writes `sensitivity.csv`, `sensitivity.json`, `sensitivity.png`, and
`sensitivity.svg`. The CSV includes the baseline, raw losses, perplexities,
signed deltas and a descending NLL sensitivity rank within each precision.
The heatmap shows all 18 groups with separate FP8 and MXFP4 columns. A dagger
marks variants that dequantize during loading. Use `--allow-partial` for a
clearly labeled interim report including missing variants, or `--no-plot`
for tables on a Python environment without Matplotlib.

The lab's evals framework (`evals/README.md` in its `apertus2_experiments` repository) also renders the
team's broader Paloma and Uncheatable harness jobs. Their native task metrics
use their own units. This runner reads the same vLLM completions service
directly to retain raw token counts and exact prompt masks for the grouped
sensitivity comparison.
