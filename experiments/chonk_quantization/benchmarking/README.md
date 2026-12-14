# Serving benchmark workflow

This directory plans benchmark clients, renders a BF16 server/measurement wrapper,
and normalizes raw results. Rendering never submits Slurm work. Execution, which
requires an explicit flag and a Slurm allocation, starts and cleans up the server and client.
The first completed run and its measurements are in the
[verified HF BF16 report](../../../docs/benchmark_2026-11-19.md).

The adapter uses vLLM's own `vllm bench serve` client. It captures the selected
runtime's `vllm bench serve --help=all` output first, then refuses to render if that
runtime does not advertise every flag used by the plan. This matters because the
repository pins a custom vLLM image and its CLI may differ from current public
vLLM documentation. Current official CLI documentation describes `--backend`,
`--base-url`, `--endpoint`, random input/output lengths, warmups, concurrency,
result JSON output, and percentile metrics; verify the selected image locally at
runtime: <https://docs.vllm.ai/en/stable/cli/bench/serve/>.

The plan uses the existing HF BF16 control settings: 4096 total sequence length,
128 generated tokens, 3968 random input tokens, 16 unmeasured warmups, 128 measured
requests, concurrency 8, seed 1234, and three separate repetitions. It records
TTFT, inter-token latency, and end-to-end latency at p50/p95/p99 in vLLM's raw
JSON output. The random workload is a throughput/latency control; it is not a
quality or loss measurement. Keep server image, checkpoint, tokenizer, request
lengths, endpoint, engine layout, and quantization module scope identical across
methods. `--random-range-ratio 0.0` requests fixed random input/output lengths,
and `--ignore-eos` prevents an early EOS from shortening the measured output;
both flags are required and must be advertised by the captured runtime help.

The client-side `--max-concurrency 8` is a global cap for this benchmark process.
It is not the same as the server's `max_num_seqs=8`, which is a per-engine
scheduler limit in `inference/chonk_vllm.py`. This plan therefore measures a
fixed-load client workload under the chosen server configuration; it does not
claim that the server is saturated or that eight is a global engine capacity.

## Prepare without running

Inside the pinned ARM64 container or an environment containing the pinned vLLM
CLI, capture help only:

```bash
uv run --no-project python -m experiments.chonk_quantization.benchmarking.plan \
  probe --output "$SCRATCH/tmp/chonk-quantization/vllm-bench-help.txt"
```

Then render a JSON plan locally/on the login node. This command does not contact
the server:

```bash
uv run --locked python -m experiments.chonk_quantization.benchmarking.plan plan \
  --config experiments/chonk_quantization/configs/hf_bf16_control.yaml \
  --model chonk \
  --tokenizer "$CHONK_HF_CHECKPOINT" \
  --checkpoint "$CHONK_HF_CHECKPOINT" \
  --server-url "$SERVER_URL" \
  --experiment-id "$CHONK_EXPERIMENT_ID" \
  --output-dir "$CHONK_RESULTS_DIR/$CHONK_EXPERIMENT_ID/benchmark" \
  --runtime-help "$SCRATCH/tmp/chonk-quantization/vllm-bench-help.txt" \
  --plan-output "$SCRATCH/tmp/chonk-quantization/$CHONK_EXPERIMENT_ID.plan.json"
```

The plan stores both the SHA256 of the YAML config and the SHA256 of the captured
runtime help transcript. A runtime help file is mandatory; do not create a fake
transcript to bypass compatibility checks. Review the JSON command list and confirm that the server is the intended
checkpoint/precision. `--model` is the server's served model name; `--checkpoint`
is provenance only and is never sent to vLLM. Use a unique experiment ID and a
new output directory for every repetition/configuration. The result path must
be outside the Git checkout or be ignored.

## Render the 4-node wrapper

`orchestrate render` writes a reviewable Spellbook server child, a one-hour
4-node/16-GPU batch wrapper, and an immutable manifest. It never invokes
`sbatch`. All model, tokenizer, EDF, repository, scratch, and output paths must
be absolute and exist at render time; the wrapper is restricted to the
`hf_bf16_control` BF16 control (`FP8=0`) and records the selected checkpoint.
The checkpoint's training-token count is intentionally marked unverified.

```bash
python -m experiments.chonk_quantization.benchmarking.orchestrate render \
  --experiment-id "$CHONK_EXPERIMENT_ID" \
  --model "$CHONK_HF_CHECKPOINT" --checkpoint "$CHONK_HF_CHECKPOINT" \
  --tokenizer "$CHONK_HF_CHECKPOINT" --container-edf "$CONTAINER_EDF" \
  --repo-root "$REPO_ROOT" --scratch-root "$SCRATCH" \
  --output-dir "$SCRATCH/tmp/chonk-quantization/$CHONK_EXPERIMENT_ID" \
  --results-dir "$CHONK_RESULTS_DIR/$CHONK_EXPERIMENT_ID" \
  --account "$SLURM_ACCOUNT" --partition "$SLURM_PARTITION" \
  --host-python "$HOST_PYTHON"
```

Before loading the model, the generated runner allocates one overlapping
container step to capture both `vllm bench serve --help=all` and `vllm serve
--help=all`. It refuses the run if the pinned image does not advertise the
exact fixed-length flags or `--no-enable-prefix-caching`; this avoids silently
changing workload semantics across custom vLLM images. The private-node health
poll bypasses inherited HTTP proxies for that request only. The server child is
started with `start_new_session=True`, and the runner terminates only its own
process groups after the benchmark. The probe has access to the parent allocation's
800 GB host-memory budget; image startup exceeded a 4 GB step limit during the
retained first attempt. The client step has a 64 GB host-memory limit. These steps
overlap the existing allocation and do not request additional nodes.

After you review all three rendered artifacts, execution requires the
wrapper's `--execute`, `CS433_BENCHMARK_APPROVED=1`, and an existing
`SLURM_JOB_ID`. It uses `srun --overlap --exact` for the server's client and
optional per-node `nvidia-smi` sampler; it does not submit a new job. The
client runs in the selected EDF with host `VIRTUAL_ENV`, `PYTHONHOME`, and
`PYTHONPATH` removed. The run status records config/EDF/runtime-help hashes and
raw JSON paths only; it does not synthesize generic loss or quality metrics.

## Execution gate

The `run` command is deliberately locked behind two independent conditions:

1. pass `--execute`; and
2. set `CS433_BENCHMARK_APPROVED=1` in a shell that already has a valid
   `SLURM_JOB_ID`.

It invokes only the benchmark client in the existing allocation. It never calls
`sbatch`, `srun`, `inference/chonk_vllm.py submit`, or `evals/chonk_pipeline.py`.
The command refuses to overwrite an existing raw JSON or log file and stops on
the first failed repetition. Example, after the server health
check:

```bash
export CS433_BENCHMARK_APPROVED=1
uv run --locked python -m experiments.chonk_quantization.benchmarking.plan run \
  --execute \
  --config experiments/chonk_quantization/configs/hf_bf16_control.yaml \
  --model chonk --tokenizer "$CHONK_HF_CHECKPOINT" \
  --checkpoint "$CHONK_HF_CHECKPOINT" --server-url "$SERVER_URL" \
  --experiment-id "$CHONK_EXPERIMENT_ID" \
  --output-dir "$CHONK_RESULTS_DIR/$CHONK_EXPERIMENT_ID/benchmark" \
  --runtime-help "$SCRATCH/tmp/chonk-quantization/vllm-bench-help.txt" \
  --plan-output "$SCRATCH/tmp/chonk-quantization/$CHONK_EXPERIMENT_ID.plan.json"
```

The output JSON from vLLM and the per-repetition `.log` are raw measurement
artifacts. Copy the exact command, help transcript hash, server image digest,
checkpoint/tokenizer hashes, Git commit, lock hash, SLURM job ID, and runtime
versions into the project result record. Do not copy throughput, memory, or
latency values into `result_template.json` until they are read from these raw
artifacts. A zero exit code is accepted only when the expected result file exists,
parses as nonempty JSON, and its matching log is retained. GPU memory still needs independent per-device collection during the
run; `vllm bench serve` does not replace `nvidia-smi` polling.

For INT8/INT4, do not change the quantization label in a plan until the Chonk
loader and kernel compatibility gates in `quantization_support.md` have passed.
The benchmark client only measures a serving endpoint; it does not quantize a
checkpoint.

## Summarize existing results without GPUs

```bash
uv run --locked python -m experiments.chonk_quantization.benchmarking.summarize \
  --manifest "$RUN_RESULTS/provenance/benchmark-manifest.json" \
  --results-dir "$RUN_RESULTS" --output "$RUN_RESULTS/recomputed-summary.json"
```

Use a new output filename. The tool retains raw-file hashes, maps output-token
throughput and latency fields, and reports the median across repetitions. It reads
HF shard file lengths and the index for logical weight storage size; the checkpoint
must remain accessible to recompute that metric. GPU memory is a shared sampled
per-device peak across warmups and all repetitions, not a per-repetition or
weight-only measurement. Missing loss, perplexity, and per-repetition GPU peaks
remain null. The completed run's canonical JSON contains three records validated
against `results.schema.json`.
