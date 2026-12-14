# Chonk HF BF16 benchmark — 2026-11-19

The first complete controlled serving benchmark finished on Clariden. Slurm job
**3980572** completed with `ExitCode=0:0` in **00:12:20**. All three measured
repetitions completed 128/128 requests with zero failures, for **384 successful
measured requests**. The server was stopped by the runner and the allocation was
released. The cancelled server child step in accounting is intentional cleanup;
the batch job and benchmark client completed successfully.

## Identity and workload

- Checkpoint: `base-iter-0059604`, the complete HF base-model export already
  published under the provider's Chonk checkpoint tree. All 44 shards are readable.
- Format: HF BF16 control. Header-only inspection found 30,877 BF16 tensors and
  101 F32 tensors, including 30,069 expert-named tensors, all BF16. This experiment
  does not establish a native BF16/FP8-expert baseline. The exact consumed-training
  token counter remains unverified; no 1T-token counter is invented.
- Hardware: four exclusive GH200 nodes, 16 GPUs, TP1/DP16/EP16; the original
  Chonk vLLM/Spellbook launch code supplies the serving engine and AGRS transport.
- Workload: vLLM random synthetic dataset, 3968 input tokens + 128 generated
  tokens per request; 16 unmeasured warmups and 128 measured requests per repetition;
  three repetitions, seed 1234, `--ignore-eos`, fixed random lengths.
- Requested client concurrency cap: 8 globally; server maximum sequences: 8 per
  engine; 512 batched tokens per engine; context 4096; GPU utilization setting 0.95.
- Prefix caching disabled. This is a fixed-load comparison, not a saturation sweep.
  Raw vLLM output also reports its own `max_concurrent_requests=16` diagnostic;
  the requested `max_concurrency=8` and all raw fields are retained without
  reinterpreting that diagnostic as a different requested workload.
- Dataset is synthetic performance input. No task quality, loss, or perplexity
  was measured. Those fields remain null in the result records.

## Measurements

| Repetition | Successful requests | Measured duration (s) | Generated tokens/s | TTFT p50 (ms) | End-to-end p50 (ms) |
| --- | --- | --- | --- | --- | --- |
| 1 | 128/128 | 50.2301 | 326.1786 | 1003.3741 | 3097.8943 |
| 2 | 128/128 | 50.3076 | 325.6763 | 1009.0402 | 3083.8547 |
| 3 | 128/128 | 49.5242 | 330.8280 | 1007.9377 | 3064.9730 |

- Median generated-token throughput: **326.1786 tokens/s**.
  Range 325.6763–330.8280; mean 327.5610;
  sample standard deviation 2.8405 tokens/s (three repetitions).
- Median of repetition TTFT p50 values: **1007.9377 ms**.
- Median of repetition end-to-end p50 values: **3083.8547 ms**.
  These are medians of repetition medians, not pooled percentiles of 384 requests.
- Maximum sampled per-device GPU memory: **99.797172224 GB**.
  All 16 GPUs were sampled once per second. The shared observation window includes
  warmups and all repetitions, after server health. It is not a per-repetition
  peak, and polling may miss shorter spikes. Per-repetition memory stays null;
  the shared peak and individual device peaks are stored in the aggregate.
  Memory includes vLLM's preallocated KV cache; server logs separate about 23 GiB
  of weights/non-Torch memory from about 66 GiB of KV cache per GPU.
- HF weight representation logical size: **216.543855433 GB**, computed
  from unique indexed shard file lengths plus the weight index. Tokenizer,
  optimizer state, runtime cache, and duplicate references to a shard are excluded.
- GB means decimal 1e9 bytes. Throughput counts generated output tokens only;
  input+output throughput is a different raw metric. Initialization, compilation,
  and warmup are excluded from each measured duration. Total allocation time
  includes these setup costs.

## Runtime and provenance

- Python 3.12.3 in the container; PyTorch
  `2.13.0a0+9186a08b2c.nv26.7.59513937`; CUDA runtime 13.3.
- vLLM `0.28.0+apertus2.200556e64`; Transformer Engine `2.17.0+2e559f06`;
  Transformers 5.17.0; compressed-tensors 0.17.0.
- Container digest:
  `sha256:1bb02ec8a61835d7cf05d938892cc2a98cb42629d4186403646c197f5e78a457`.
- Upstream Git base: `919b66a2dfa857e75c42ceb7785f51c5e1c9379e`.
  Student code was an uncommitted overlay. The exact submitted source snapshot,
  configuration/lock/EDF hashes, rendered scripts, and postprocessor hash are
  retained; the base Git commit alone does not identify that overlay.
- Successful run source snapshot SHA256:
  `48e4245f44e9d62030d80c8dccede919343c5ce2892c8c7906105a650ad22b60`.
- Runtime help was captured with `--help=all`; all required flags and a small
  CUDA arithmetic check passed before the model was loaded.

## Artifacts and reproduction

The complete local mirror is under the Git-ignored directory
`experiments/chonk_quantization/results/hf-bf16-benchmark-20261119-2/`.

- [Committed measurement summary](../experiments/chonk_quantization/report/data/hf-bf16-control-20261119.json)
  contains the three repetition values and source hashes, without personal paths.
- The full canonical `benchmark-summary.json` contains three schema-valid records.
  Raw repetitions are named `hf-bf16-benchmark-20261119-2-rep-01.json` through
  `-rep-03.json` in the ignored mirror above.
- The verified local archive is `experiments/chonk_quantization/results/chonk-benchmark-3980572.zip`.
  Complete logs, raw results, and archives remain on CSCS and in the local mirror;
  they are not tracked in Git.
- `gpu-memory-*.log`, `server-child.log`, per-repetition client logs,
  `runtime-versions.json`, and `provenance/` hold the underlying evidence.
- The same artifacts remain in the confirmed private project results directory
  on Clariden. No weights or SSH private keys were downloaded, copied into the
  checkout, or included in the source snapshot. No Git commit or push was made
  during the run; later publication preserves the frozen run-source identity.
- The final synchronized source passed all 119 repository unittests on Clariden;
  the test transcript is retained in `provenance/final-unittest.log`. All 26 new
  tests and the new-code Ruff/ty checks passed on Windows as well. Existing Windows
  full-suite limitations are recorded in [setup validation](setup_validation.md).

On Clariden, existing results can be reprocessed without a GPU allocation:

```bash
uv run --locked python -m experiments.chonk_quantization.benchmarking.summarize \
  --manifest "$RUN_RESULTS/provenance/benchmark-manifest.json" \
  --results-dir "$RUN_RESULTS" --output "$RUN_RESULTS/recomputed-summary.json"
```

Use a new output filename; the tool refuses to overwrite existing results.
To run a new experiment, render a fresh run using
the [benchmark guide](../experiments/chonk_quantization/benchmarking/README.md),
then review its checkpoint, image digest, requested resources and workload.

## Diagnostic attempts retained

| Job | Purpose | Nodes | Elapsed | Outcome |
| --- | --- | --- | --- | --- |
| 3980223 | CUDA/PyTorch smoke test | 1 | 00:00:29 | Completed; tiny CUDA operation passed |
| 3980419 | First benchmark attempt | 4 | 00:01:17 | Failed before model load: image startup step limited to 4 GB host memory |
| 3980520 | Isolated runtime probe | 1 | 00:01:24 | Container step completed; supervisor rejected summary-only CLI help; fixed to `--help=all` |
| 3980572 | HF BF16 benchmark | 4 | 00:12:20 | Completed; 3/3 repetitions, 384/384 measured requests successful |

Failed attempts are retained under the local `results/diagnostics/` directory.
The successful run used the preemptable partition. The
server/benchmark implementations remain upstream; additions are allocation
overrides, reproducibility guards, orchestration and measurement normalization.
INT8/INT4 kernel compatibility and the native mixed-precision quality baseline
remain subsequent research work.
