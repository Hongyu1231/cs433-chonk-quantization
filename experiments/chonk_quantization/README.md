# CS-433 Project 2: Chonk 120B MoE weight quantization

**Report:** [`report/latex/main.pdf`](report/latex/main.pdf)
(LaTeX source in [`report/latex/`](report/latex/)).

[Interactive Figure 2](https://hongyu1231.github.io/cs433-chonk-quantization/experiments/chonk_quantization/report/latex/figure2.html) compares all 18 weight groups.
For offline use, open [figure2.html](https://github.com/Hongyu1231/cs433-chonk-quantization/blob/d13e103e0a33ed1037392a592b691315261a1a23/experiments/chonk_quantization/report/latex/figure2.html) on GitHub, select **Download raw file** and open the saved file in your browser.
See the [interaction guide](../../README.md#interactive-figure-2) for overlapping points.

We quantize each of the 18 weight groups of Chonk, a 120B hybrid KDA + MoE
language model from the Swiss AI Initiative, to FP8 or MXFP4 one group at a
time. That gives 37 artifacts: one BF16 control and 36 variants. We measure
WikiText-2 loss and vLLM serving throughput and memory for each variant.

## Code organization

| Path | Contents |
| --- | --- |
| [`weight_groups.py`](weight_groups.py) | The 18 weight groups and the tensor names each one covers |
| [`configs/grouped_fp/`](configs/grouped_fp/) | One export spec per artifact (37 files) |
| [`member_1_quantization/`](member_1_quantization/) | FP8/MXFP4 codecs (`float_formats.py`), grouped exporter (`export_grouped.py`, `weight_bank.py`), static validation, smoke tests, vLLM FP8 fix (`vllm_shim/`) |
| [`member_2_evaluation/`](member_2_evaluation/) | WikiText-2 data preparation, rolling-window NLL scoring, Slurm array job, summary and heatmap |
| [`member_3_performance/`](member_3_performance/) | Native vLLM loaders for KDA and MoE layers, serving benchmark, result collection, size table |
| [`benchmarking/`](benchmarking/) | Shared vLLM serving-benchmark workflow used by Member 3 |
| [`report/`](report/) | LaTeX report, committed result files in [`report/data/`](report/data/), figure script |
| [`../../tests/`](../../tests/) | Unit tests (files starting with `test_chonk_`, `test_member`, `test_benchmark_summary`, `test_clariden_preflight`) |

`inference/`, `evals/` and `scripts/clariden/` hold the parts of the lab's
shared Apertus 2 code that our scripts call. We reuse them unchanged except for
two server examples added in `inference/examples/`.

## Setup

For the public CPU workflow, use **Python 3.11** in a fresh virtual environment.
Run commands from the repository root unless a step changes directory.
Install the pinned public dependencies, including Hugging Face
[tokenizers](https://github.com/huggingface/tokenizers) for the local scoring test.

```bash
python -m pip install -r requirements-cpu.txt
```

The Clariden environment is separate. [pyproject.toml](../../pyproject.toml)
and [uv.lock](../../uv.lock) pin the private Swiss AI Spellbook dependency
for lab users (`uv sync --locked`). The published serving measurements use
the [vLLM container](../../inference/vllm-apertus2.toml)
(vLLM 0.28.0+apertus2.200556e64).

## Reproduce without a GPU

These steps use only files committed to the repository.

```bash
# 1. Unit and integration tests. Verbose mode lists each optional skip.
python -m unittest discover -s tests -v

# 2. Weight-size table for all 37 artifacts (report Table III)
python -m experiments.chonk_quantization.member_3_performance.size_table

# 3. Table II and Figure 2 from the published results, then the PDF
cd experiments/chonk_quantization/report/latex
python performance_figure.py
tectonic -X compile main.tex   # or latexmk -pdf main.tex
```

The suite checks the benchmark wrapper and execution guards with a
non-running server fixture. It also exercises rolling-window scoring with
a small in-memory tokenizer and simulated responses. The following checks
need additional resources and report explicit skips when unavailable.

- Three CPU tensor checks require PyTorch.
- Two legacy launch-script checks require the lab adapters
  `tools.inference.vllm_server` and `evals.megatron_eval` with their dependencies.
  These adapters are outside the public checkout. Lab users can run these
  checks in the full Apertus environment with those modules on the import path.
- The real tokenizer integration check requires the authorized Chonk
  `tokenizer.json` at `conversions/chonk/reference/tokenizer.json`.

Table II and Figure 2 use the archived benchmark results. Regenerating them
does not launch jobs or require the private adapters. See the
[report build instructions](report/latex/README.md) for Tectonic setup.

Figure 1 is drawn by
[`member_2_evaluation/summarize_quality.py`](member_2_evaluation/summarize_quality.py)
from the raw per-token scores, which stay on the cluster; its numbers are
committed in [`report/data/`](report/data/) as CSV and JSON.

## Data and models

- **Source model.** Chonk checkpoint `base-iter-0059604` in BF16 Hugging Face
  format (216.54 GB). It is an unreleased Swiss AI model, provided by the
  hosting lab on the CSCS Clariden cluster.
- **Our 37 artifacts** (380.6 GB on disk thanks to hard links) are on Clariden at
  `/capstor/store/cscs/swissai/infra01/users/hongyuchen/cs433/chonk_quantization/grouped-fp-20261203-v1/`.
  They are too large for GitHub. Their identities and file hashes are in
  [`team/MEMBER1_GROUPED_HANDOFF.md`](team/MEMBER1_GROUPED_HANDOFF.md) and
  [`member_1_quantization/reports/`](member_1_quantization/reports/).
- **WikiText-2.** The raw validation split from Hugging Face
  (`Salesforce/wikitext`, revision `b08601e`). The download and preparation
  command is in the [Member 2 guide](member_2_evaluation/README.md).
- **Results.** All numbers in the report come from the files in
  [`report/data/`](report/data/) (see its [README](report/data/README.md)).

## Reproduce on Clariden (GPU)

With access to the source checkpoint and a CSCS account:

1. **Export the 37 artifacts** (one CPU node, about 25 minutes):
   [`member_1_quantization/export_grouped.sbatch`](member_1_quantization/export_grouped.sbatch),
   described in [GROUPED_EXPORTS.md](member_1_quantization/GROUPED_EXPORTS.md).
   Then run the smoke test in
   [`smoke_grouped.sbatch`](member_1_quantization/smoke_grouped.sbatch).
2. **Score WikiText-2** (BF16 first, then a 36-task array):
   [Member 2 guide](member_2_evaluation/README.md).
3. **Serving benchmark** (19 jobs, each with its own BF16 control):
   [Member 3 guide](member_3_performance/README.md), section
   "Repeat the benchmark on Clariden".

## Development notes

The sections below are the team's working notes from the project. The earlier
INT8/INT4 artifacts they mention are not part of the reported 37 artifacts.

## Start here: choose your workspace

Each member has a dedicated directory with code entry points, editable configs,
and a README describing exactly what to implement and how to hand it off:

```text
experiments/chonk_quantization/
  member_1_quantization/   Member 1: export and validate the 37 grouped float artifacts
  member_2_evaluation/     Member 2: fixed data protocol and quality runner
  member_3_performance/    Member 3: loading adapter and performance runner
  team/                   Shared artifact/profile/result interfaces and examples
  report/                 One report section per named editor
  benchmarking/           Existing shared BF16 benchmark engine; reuse it
  configs/                Existing native/BF16 controls and blocked candidates
  results/                Ignored local measurements; weights stay on CSCS
```

> **2026-12-03:** Grouped FP8/FP4 is the active Member 1 scope. All 37 artifacts are
> exported and statically validated on CSCS; see the
> [Member 1 grouped handoff](team/MEMBER1_GROUPED_HANDOFF.md). The previous
> [Member 1 handoff](team/MEMBER1_HANDOFF.md) describes the historical integer artifacts.

1. **Member 1:** open [your README](member_1_quantization/README.md), use the
   `configs/grouped_fp/` specs, run the grouped exporter and validator, and deliver
   each `artifact.json` with its static report and honest loader capability state.
2. **Member 2:** follow the [quality runbook](member_2_evaluation/README.md) to
   freeze WikiText-2, evaluate the grouped BF16 baseline and both precision
   variants per group, then generate the sensitivity map.
3. **Member 3:** open [your README](member_3_performance/README.md), fill
   `loader_profile.yaml` / `performance_protocol.v1.yaml`, implement `loading.py`
   and `run_performance.py`, and call the existing benchmark engine.

See [the worked handoff](team/WORKED_HANDOFF.md) for the exact function signatures,
CLI help commands, sample input JSON, output layouts, and result identities.
The grouped exporter and quality runner have dedicated runbooks.

The root `evals/`, `inference/`, and `conversions/` directories are existing
upstream infrastructure consumed by these workspaces. Start work in your own
directory and add a thin adapter instead of replacing those systems.
The shared `benchmarking/` engine remains at its existing import path to preserve
the reproducibility of the measured BF16 control.

## Research scope and measured status

Our active contribution is a reproducible comparison of one-group FP8 and FP4
weight changes against the matching HF BF16 control. Measure quality,
generation throughput, latency, peak GPU memory, and physical weight storage.
The first measured HF BF16 control benchmark is complete; see the
[verified run report](../../docs/benchmark_2026-11-19.md) for raw-data links,
workload settings, and measured results. Native mixed precision and integer
quantization remain separate follow-up experiments.

Team members should start with the [file ownership and deliverables](team/README.md),
[shared interfaces](team/INTERFACES.md), and [scientific report templates](report/README.md).
These name each member's files, acceptance checks, handoffs, and work dependencies.

## Architecture and current status

Inspected upstream `eval-kda-120b-chonk` at
`919b66a2dfa857e75c42ceb7785f51c5e1c9379e` on 2026-11-19.

| Existing component | Responsibility / reuse |
| --- | --- |
| `main.py` | Loads `build() -> Sweep`; lists, exports CSV, renders and submits Spellbook jobs |
| `pyproject.toml`, `uv.lock` | Host orchestration environment, Python >=3.11; Spellbook 0.3.1 pinned to `93a3b43436c5ca9068d993e1e4b6f2110050af6e`; GPU stack is in the container |
| `evals/kda_120b_chonk.py` | Native Megatron task groups; evaluation Core pin `2861186bd504a523257e3a7339b69cd2cc70ff61`; existing personal storage/account/reservation defaults need overrides |
| `evals/chonk_pipeline.py` | Converts if needed, validates HF shards, submits server and evaluation jobs, monitors and cancels owned jobs; this command has **no dry-run** |
| `evals/chonk_vllm.py`, `evals/main.py` | Existing harness tasks and API clients; use `render-api` to inspect, `submit-api` launches jobs |
| `inference/chonk_vllm.py` | BF16 or online-FP8 MLP serving using the custom pinned vLLM image |
| `conversions/chonk/README.md`, `export.py` | Existing native-to-HF export, weighted/config-only reference modes; direct Bridge recipe differs from pipeline's converter recipe |
| `inference/vllm-apertus2.toml`, `evals/hfconverter.toml` | Separate ARM64 serving and conversion environments; serving image verified by the completed BF16 run, conversion environment not exercised |

`native_eval.py` is a thin allocation/storage override for the native task config.
`workflow.py` validates configs, prints plans, and calls existing renderers. It has
no submit command. There is no replacement converter, inference engine, evaluation
harness, or home-grown integer quantizer.

The intended baseline is BF16 for most weights with FP8 expert weights, as supplied
by Swiss AI. The actual checkpoint metadata, serialized tensor/scales, and loader
behavior must confirm both storage and execution precision. The native config's
BF16 execution arguments alone do not prove that expert FP8 storage is preserved.

The existing HF path is different: `FP8=0` is BF16; `FP8=1` quantizes routed/shared
experts and dense MLPs online in 128x128 FP8 blocks. Neither is INT8. Conversion
currently requests BF16 and may change storage precision. Base and long-context
checkpoints are distinct; ask Allen Huang which exact iteration represents the
target 1T-token model, record its counters, and never substitute a later checkpoint.

| Config | Purpose | Ready now |
| --- | --- | --- |
| `configs/baseline.yaml` | Native mixed-precision reference, pending checkpoint/loader inspection | Plan; native script rendering on Linux |
| `configs/hf_bf16_control.yaml` | BF16 HF control for integer comparisons in the same serving engine | Completed 3-repetition serving benchmark; see the run report |
| `configs/int8.yaml` | W8A16 candidate, BF16 activations if a compatible kernel exists | Plan only; loader/kernel/format validation required |
| `configs/int4.yaml` | W4A16 candidate, same module scope and workload | Plan only; loader/kernel/format validation required |

See [framework support and compatibility gates](quantization_support.md). Confirm
the installed image before selecting per-channel/group scales, symmetry, group size,
AWQ/GPTQ/RTN, calibration, or an export format. Leave unselected choices null.
Integer rendering fails even if a candidate config's status is manually changed.

## Git and local environment

The project repository is [cs433-chonk-quantization](https://github.com/Hongyu1231/cs433-chonk-quantization).
The setup, benchmark adapters and English team templates were developed in the
original fork from the Swiss AI `eval-kda-120b-chonk` branch. The project retains
the inference examples and tested Chonk Spellbook and container pins. The
benchmark's frozen source snapshot identifies the code executed for the earlier
run.

Local Python 3.13.5 and the unchanged lock are installed in `.venv`. Tooling (`uv`,
Ruff, ty) is isolated in ignored `.deps/tools`. The current checkout supports:

```powershell
.\.venv\Scripts\python.exe -m experiments.chonk_quantization.workflow validate
.\.venv\Scripts\python.exe -m experiments.chonk_quantization.workflow plan --config experiments/chonk_quantization/configs/int8.yaml
.\.venv\Scripts\python.exe -m unittest tests.test_chonk_quantization -v
```

For a new checkout, use `uv sync --locked --extra prompts`. The dependency uses
GitHub SSH, which is separate from CSCS authentication. The
[Clariden guide](../../docs/clariden_setup.md) documents authenticated HTTPS as an
alternative without editing the lock or persistent Git configuration.

On Windows, use validation/planning and edit files locally. Render final scripts
on Clariden/Linux: upstream renderers use native `Path` resolution and a Windows
render can embed drive letters/backslashes in a cluster script. GPU libraries are
installed inside the pinned ARM64 containers, not into this host environment.

## Configure and render the native baseline

Complete [account, SSH, allocation and storage setup](../../docs/clariden_setup.md).
Copy `.env.example` values into the repository-root ignored `.env`, or export them
in the shell. The workflow reads the root `.env` only. Use an explicit writable
artifact root and a different run identifier for every repetition/configuration.

```bash
export SLURM_ACCOUNT='<CONFIRMED_SLURM_ACCOUNT>' SLURM_PARTITION=normal
export SLURM_RESERVATION=''
export CHONK_EXPERIMENT_ID=baseline-$(date -u +%Y%m%dT%H%M%SZ)
export CHONK_NATIVE_ROOT='<CONFIRMED_NATIVE_ROOT_CONTAINING_ITER_DIRECTORIES>'
export CHONK_MEGATRON_ROOT='<READABLE_COMPATIBLE_MEGATRON_CHECKOUT>'
export CHONK_NATIVE_EDF='<ABSOLUTE_READABLE_NATIVE_EVAL_EDF>'
export CHONK_RESULTS_DIR='<WRITABLE_PROJECT_RESULTS_PATH>'
export CHONK_CACHE_ROOT="$SCRATCH/tmp/chonk-quantization/cache"
export WANDB_PROJECT='' WANDB_ENTITY=''
# Set this to the confirmed target iteration, not latest.
export CHONK_STEP='<CONFIRMED_ITERATION>'
uv run --locked python -m experiments.chonk_quantization.workflow render \
  --config experiments/chonk_quantization/configs/baseline.yaml \
  --step "$CHONK_STEP" --output-dir "$SCRATCH/tmp/chonk-quantization/rendered"
```

This renders the existing English task suite at its upstream 8-node/32-GPU recipe.
It does not load a checkpoint or verify its precision/access. Review the resulting
script and allocation cost before submitting it. Native
`evals/main.py latest|steps|all` submits immediately, as does `chonk_pipeline.py`.
For other native groups, the thin `native_eval.py` config can be passed to the
existing evaluator after review; Paloma/RULER have larger upstream resource recipes.

## HF BF16 control and subsequent integer workflows

Reuse an existing verified HF export where possible. If conversion is needed,
use the conversion guide (`conversions/chonk/README.md`) or the evaluation
pipeline (`evals/README.md`) in the lab's `apertus2_experiments` repository; first review its pins, precision effects, module
mapping, and allocation with the provider. Conversion itself consumes GPUs. Never write into the provider's checkpoint directories.

```bash
export CHONK_EXPERIMENT_ID=hf-bf16-$(date -u +%Y%m%dT%H%M%SZ)
export CHONK_HF_CHECKPOINT='<CONFIRMED_MATCHING_HF_CHECKPOINT>'
export CONTAINER_EDF="$PWD/inference/vllm-apertus2.toml"
export FP8=0
uv run --locked python -m experiments.chonk_quantization.workflow render \
  --config experiments/chonk_quantization/configs/hf_bf16_control.yaml \
  --output-dir "$SCRATCH/tmp/chonk-quantization/rendered"
```

The HF control and integer plans share 4 nodes/16 GPUs, sequence length 4096,
maximum eight sequences per engine, 512 batched tokens, seed, module scope, and
warmup/repetition counts. The completed HF control fits this allocation; integer
kernel compatibility remains unverified. YAML warmup/request/repetition fields
alone do not cause an evaluation harness to run warmup requests; the benchmark
adapter passes them to the verified vLLM client. Native batch size
and vLLM sequence concurrency have different semantics: compare integer variants
against the HF BF16 control in the same engine, and report the native reference
separately. If integer kernels require FP16 activations, create a matching FP16
control rather than silently changing this BF16 comparison.

After the server is running, render upstream API clients:

```bash
export CHONK_EVAL_ROOT="$SCRATCH/tmp/chonk-quantization/$CHONK_EXPERIMENT_ID/clients"
export EVAL_RESULTS_ROOT="$CHONK_RESULTS_DIR/$CHONK_EXPERIMENT_ID/quality"
export VLLM_MAX_MODEL_LEN=4096
export WANDB_PROJECT='' WANDB_RUN_GROUP="$CHONK_EXPERIMENT_ID"
export SERVER_URL='http://<ALLOCATED_NODE_IP>:8000'
uv run --locked python evals/main.py render-api \
  --config evals/chonk_vllm.py --model "$CHONK_HF_CHECKPOINT" \
  --server-url "$SERVER_URL" --group english --same-node \
  --output-dir "$SCRATCH/tmp/chonk-quantization/$CHONK_EXPERIMENT_ID/rendered-clients"
```

Client caches currently use the upstream Ritom paths for `$USER`; verify their
availability/quotas. API clients may reserve an exclusive node even when they
only use CPUs. W&B is opt-in here to avoid upstream team/project defaults.
For each integer candidate: complete the compatibility gates, pin the working
quantizer/runtime, select identical target modules, record calibration data and
expert coverage if required, export to a new directory, verify scales/tensor names
and logits, then add a tested adapter that passes the real quantization metadata to
the existing serving launcher. Only then enable that candidate for benchmark runs.

## Metrics, provenance, and scientific comparison

Use one JSON record per repetition based on [result_template.json](result_template.json)
and [results.schema.json](results.schema.json). Null means unmeasured/unselected;
never replace missing results with zero. Keep raw harness JSON, server/client logs,
SLURM accounting, configs and records under the explicit external results root.
The in-repository `results/` directory is ignored except `.gitkeep`; deliberately
review and add only small sanitized summaries for the final report.

Before a run, record Git commits (experiment, Core, Bridge, harness, quantizer),
configuration and lock SHA256, exact container digest/EDF SHA256, Python/Torch/CUDA/
vLLM/TE versions **from the executing container**, checkpoint iteration/content
manifest, tokenizer hash, dataset revision/split/subset/hash, random seeds, parallelism,
calibration recipe and SLURM job ID. Commit clean experiment code or archive the
complete dirty source snapshot; a Git HEAD alone does not identify uncommitted code.
Root `uv.lock` does not pin GPU packages or dataset contents.

The measurement procedure and existing quality tasks are documented in
[measurement_protocol.md](measurement_protocol.md). Do not compute speedup from
different engines, checkpoints, input/output lengths, caching, or parallel layouts
without marking those as confounders. Retain all repetitions and failed/OOM runs.
Report medians and variability, throughput ratios, loss/perplexity changes, memory
ratios, and weight-storage ratios with the exact comparison denominator.

## Validation and remaining work

Run the repository's lock, unittest, Ruff and ty checks in addition to the focused
adapter tests. See [docs/setup_validation.md](../../docs/setup_validation.md) for
the actual local outcomes and Windows limitations. Shell syntax checks do not
validate SLURM permissions, image access, checkpoint compatibility, or CUDA kernels.
Follow-up setup established SSH access, the Slurm association, user-scoped ARM64
Python/uv, and the locked Clariden host environment. Smoke job 3980223
passed. See the validation record for actual versions and checkpoint completeness.
The [benchmark adapter](benchmarking/README.md) verified the installed vLLM CLI,
then completed job 3980572 with 384/384 successful measured requests. The
[run report](../../docs/benchmark_2026-11-19.md) links raw results, normalized
records, memory samples, runtime versions, and the submitted source snapshot.
The 1T-token checkpoint identity and integer
compatibility were not pursued further; the grouped FP8/MXFP4 study replaced
the integer work.
