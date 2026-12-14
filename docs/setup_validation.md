# Setup inspection and validation record

Initial local checks were performed on Windows / PowerShell on 2026-11-19,
before cluster access. The follow-up cluster validation below records subsequent
SSH setup, the GPU smoke test, and the completed HF BF16
benchmark. Private-key contents were
never printed, copied, or uploaded; standard OpenSSH performs authentication.

## Inspected and preserved

The supplied workspace was empty. Cloned the complete upstream history and
selected the requested branch as the initial checkout:
`eval-kda-120b-chonk`, commit `919b66a2dfa857e75c42ceb7785f51c5e1c9379e`.
Read the repository README/layout, `main.py`, `pyproject.toml`, lock format and
dependency pins in `uv.lock`, `.env_example`, native Chonk eval config,
`evals/chonk_pipeline.py`, `evals/chonk_vllm.py`, `inference/chonk_vllm.py`,
the conversion/inference/evaluation READMEs, Bridge export, existing tests,
and the serving/conversion EDFs and Spellbook SLURM templates.

The team repository is a **private fork** of `swiss-ai/apertus2_experiments`.
`origin` points to the team fork and `upstream` to Swiss AI, with
`remote.pushDefault=origin`. The local base branch tracks upstream. The setup,
benchmark adapters and English team/report templates were first published on
`eval-kda-120b-chonk` and then merged into the fork's `main` branch; the Git
history records both steps.

The original launch/evaluation/inference/conversion code, `pyproject.toml` and
`uv.lock` remain unchanged. Updated README links, removed the assumed
SLURM account from `.env_example`, extended `.gitignore`, and added LF attributes.
New work is under docs/, scripts/slurm/, experiments/chonk_quantization/, and
four focused test modules. No fabricated support or measurements are included.

## Local checks

| Check | Result |
| --- | --- |
| Locked environment | Passed: Python 3.13.5; `uv sync --locked --extra prompts`; 38 installed packages including pinned Spellbook 0.3.1 |
| `uv lock --check --offline` | Passed; lock unchanged |
| New focused unittests | 5 passed; validates allocation overrides, native rendering without subprocess submission, account requirements and integer/FP8 guards |
| YAML configs / comparability | Four configs parse; integer plans match the BF16 HF control on declared workload/resource fields |
| JSON schema and template | Parsed; Draft 2020-12 schema checked; unmeasured template validates (using the existing local jsonschema package, not a new project dependency) |
| New Python Ruff and ty | Passed |
| New shell scripts | All four pass Git Bash `bash -n`; embedded Python parses; files have LF line endings |
| `git diff --check` | Passed |
| Full upstream unittest comparison | 93 pristine upstream tests vs 98 modified-tree tests, identical 7 failure IDs and 5 error IDs; all 5 additions pass |
| Full-tree Ruff | 13 existing issues, identical before/after; none in new code |
| Full-tree ty | 34 diagnostics in pre-existing code/tests; missing GPU/harness/server libraries, Windows `signal.alarm`, upstream typing errors; none in new code |
| Final focused checks | All 26 new tests passed on Windows; Ruff and ty passed for all new Python code; shell/YAML/TOML checks and unchanged offline lock check passed |
| Linux full suite for the completed benchmark source | All 119 tests passed on Clariden after synchronizing the benchmark/postprocessor source overlay; this precedes the later team-template-only additions |

The full-suite comparison used an ignored `git archive HEAD` source snapshot,
the same installed environment, and process-local USER/SCRATCH plus Git Bash on
PATH. Logs and structured failure IDs are in ignored `.deps/upstream-suite.*`
and `.deps/current-suite.*`. The failures/errors concern Windows path separators
and casing, Bash handling of generated Windows paths, absent POSIX signal alarms,
symlink privilege, and an upstream `tools.conversion.hfconverter` mock/import
assumption. The full suite is **not green** on this Windows host. No existing
pipeline implementation was changed to hide those failures.

Run the full suite on Clariden/Linux after future code changes and before a
model evaluation.
Do not install CUDA/transformers/Megatron into the host merely to silence optional
container-only type-check errors.

## Commands to repeat locally

From the Windows repository root:

```powershell
.\.deps\tools\Scripts\uv.exe lock --check --offline
.\.venv\Scripts\python.exe -m experiments.chonk_quantization.workflow validate
.\.venv\Scripts\python.exe -m unittest tests.test_chonk_quantization -v
.\.deps\tools\Scripts\ruff.exe check experiments/chonk_quantization tests/test_chonk_quantization.py
.\.deps\tools\Scripts\ty.exe check experiments/chonk_quantization tests/test_chonk_quantization.py
git diff --check
```

For full Windows tests, the USER/SCRATCH variables used in cluster-oriented tests
can be supplied just for that PowerShell process; they do not confer cluster access:

```powershell
$env:USER = $env:USERNAME
$env:SCRATCH = Join-Path (Get-Location) '.deps/test-scratch'
$env:PATH = 'E:\Git\bin;' + $env:PATH
.\.venv\Scripts\python.exe -m unittest discover -v
```

Use the installed Git Bash location on another workstation. For shell syntax:

```powershell
& 'E:\Git\bin\bash.exe' -n scripts/slurm/test_gpu.sh
& 'E:\Git\bin\bash.exe' -n experiments/chonk_quantization/scripts/run_baseline.sh
& 'E:\Git\bin\bash.exe' -n experiments/chonk_quantization/scripts/run_int8.sh
& 'E:\Git\bin\bash.exe' -n experiments/chonk_quantization/scripts/run_int4.sh
```

On Clariden after transferring the setup and preparing the locked environment:

```bash
uv lock --check
uv run --locked python -m unittest discover -v
uv run --locked python -m experiments.chonk_quantization.workflow validate
bash -n scripts/slurm/test_gpu.sh
# When Ruff/ty are installed in your separate host tooling environment:
ruff check .
ty check
```

## Follow-up cluster validation (2026-11-19)

The CSCS User Portal and signed certificate established the actual Unix/SSH
username; it differs from the browser sign-in email. The corrected personal
SSH config and account values remain Git-ignored. The key was generated locally
and signed through the CSCS portal; only the public certificate is stored on the
workstation. Ela and Clariden SSH connections succeeded.

Clariden's Slurm association query confirmed the project account. Project storage,
personal Iopsstor/Ritom scratch and quota information are readable. The portal's
Clariden resource showed Erred, but login, association discovery and the smoke
job all succeeded; the portal label was not treated as scheduler authority.

Smoke job **3980223** completed with `ExitCode=0:0` in **29 seconds** on
one exclusive GH200 node. The one-task step saw one CUDA device, and its small
CUDA allocation/addition/synchronization check passed. Actual container versions:
PyTorch `2.10.0a0+b4e4ee81d3.nv25.12`, CUDA runtime `13.1`, architecture aarch64,
compute capability 9.0. This is an infrastructure check, not a Chonk benchmark.
The initial script logged a CXI rendezvous-network warning; subsequent scripts
include the recommended `--network=disable_rdzv_get` option.

The login node's original Python was 3.6.15. User-scoped uv 0.13.9 and ARM64
Python 3.13.5 are now installed; the unchanged locked environment was successfully
created on Clariden. Full Git source bundles transferred the upstream project and
pinned Spellbook commit without transferring GitHub credentials or SSH keys.

HF base iteration 59000 has readable metadata but an incomplete/unreadable shard
set. Base iteration 59604 and long-context iteration 3576 each have 44 readable
shards. Their configs declare BF16, and the HF index declares 216,537,179,792
tensor-data bytes. This does not verify the native checkpoint's mixed precision
or the consumed-token counter. The pinned vLLM manifest is accessible through
the registry's anonymous pull-token flow; its compressed layers total about
15.13 GB. Subsequent runs verified the actual serving image, CUDA,
model loading, and the benchmark CLI, as recorded below.

A later metadata-only inspection read all 44 safetensors JSON headers (3,871,304
header bytes, no tensor payload). It found 30,877 BF16 tensors and 101 F32 tensors;
all 30,069 expert-named tensors were BF16. Thus this HF export is a BF16/F32
control and does not preserve FP8 expert storage. The native base path in the
inherited conversion README was not present; no different native checkpoint was
silently substituted.

## Completed HF BF16 benchmark

Job **3980572** completed successfully on four GH200 nodes / 16 GPUs in
**00:12:20**, using the preemptable partition. Three repetitions each
completed 128/128 measured requests, with zero failures. The runner stopped its
server processes and released the allocation. The
[run report](benchmark_2026-11-19.md) records throughput, latency, shared GPU-memory
samples, logical weight storage, exact workload, runtime versions, source hashes,
diagnostic attempts, and links to the raw and canonical JSON artifacts.

The serving container ran Python 3.12.3, PyTorch
`2.13.0a0+9186a08b2c.nv26.7.59513937`, CUDA runtime 13.3, and vLLM
`0.28.0+apertus2.200556e64`. Full CLI help and a small CUDA operation passed
before model loading. The HF BF16 control was measured with fixed synthetic
requests; no quality, loss, native mixed-precision, or integer result is implied.
The synchronized benchmark/postprocessor source passed all **119** repository
unittests on Clariden before the later team templates were added.

## Team templates follow-up (2026-11-19)

Added the three-member ownership/deliverables/dependency plan, shared manifest and
profile templates, explicit unimplemented function boundaries, and report sections.
Offline checks parsed all six new Python files, two JSON templates and four YAML
templates, and checked relative links in fifteen new Markdown files. All four
function templates and module CLIs fail clearly without creating output or loading
models. New-code Ruff/ty and all 26 existing focused tests passed. No new cluster
job or model measurement was performed for this documentation/scaffold change.

## Main-branch integration

The fork's main branch and Chonk branch had diverged. Integration retains both
histories, main's generic vLLM examples/tests and README guidance, and the tested
Chonk Spellbook 0.3.1/container pins. All 31 targeted tests, including the generic
inference tests, passed locally; the unchanged lock passed the offline check.
The earlier Linux full-suite count remains the historical benchmark validation.
No new GPU run was performed for this merge.

`setup_bundle_manifest.json` records the first-publication overlay at commit
`c73c7322e5dd902d29e877c31712d7fa623a58c3`, before this main-branch integration.
Use that revision when checking its file hashes; use the merge commit/tree for
the integrated source. The original benchmark snapshot identity is unchanged.

## Named member workspaces

Moved the unimplemented quantization and evaluation entry points into explicit
`member_1_quantization/` and `member_2_evaluation/` directories. Loading and
performance adapters now live in `member_3_performance/`; the measured shared
benchmark engine remains at its original import path. Each workspace includes
editable draft configs, implementation instructions, input/output contracts,
and safe CLI entry points. `team/WORKED_HANDOFF.md` supplies an end-to-end example.

All five entry points support `--help` and refuse unimplemented execution without
creating outputs or launching work. The updated workspace checks parsed 8 Python,
4 JSON, and 9 YAML files and verified Markdown links. Ruff, ty, and the 31 targeted
tests passed. Repository documentation and member workspaces are maintained in
English. No new GPU job or measurement was performed.

## Remaining inputs

The ignored docs/ssh_config.local and .env hold verified personal account values;
the reusable shared template retains placeholders for other team members.
Still verify the intended checkpoint's 1T-token metadata and native loader precision.
Integer Chonk loader/kernel/format support remains unverified in the pinned image.

The [Clariden guide](clariden_setup.md) provides discovery, transfer, environment,
and smoke-test commands. Every cluster job, including a tiny smoke test, conversion, server and
evaluation client, uses the project's GPU allocation, so check its cost first.
The local validation commands above use no cluster resources.
The source-only bundle remains an alternative transfer mechanism.
