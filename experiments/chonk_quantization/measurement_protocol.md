# Measurements and workload controls

This protocol reuses the existing vLLM/harness execution infrastructure. The setup
now includes a [driver for the existing vLLM benchmark](benchmarking/README.md).
Execute these measurements only inside a
Slurm allocation, after the loader compatibility checks pass.

## Throughput and latency

Use the pinned runtime's `vllm bench serve --help` inside the server-compatible
image to select its supported benchmark CLI; current upstream flags may differ
from this custom build. Store the exact help/version and command with raw output.
Fix a prompt/token dataset revision, prompt order, input/output token lengths,
EOS policy, sampling parameters, request rate/concurrency, prefix caching, CUDA
graph policy, TP/DP/EP layout, GPU utilization limit, KV dtype and server image.
Measure one isolated server with one client workload at a time. Do not mix a
throughput run with concurrent quality clients.

Proposed configs specify 16 warmup requests, 128 measured requests and three
independent repetitions. Warm up both compilation and kernels, exclude warmup
from timing, and record actual token counts rather than requested maximum tokens.
Define `throughput_tokens_per_second` as total generated output tokens divided by
the common wall-clock interval from first measured submission to last completion.
If also reporting input+output throughput, give it a separate field. Record
prefill/decode metrics separately when the benchmark exposes them. Report TTFT,
per-request end-to-end latency and inter-token latency with units and percentile
definitions. Do not add input/output throughput or per-GPU throughput together
without a documented common time interval.

## GPU memory

Capture process/device memory on **every GPU on every node**, with a stated polling
interval (e.g. `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` in each
allocated node). Preserve rank/device/timestamp and the unit from the raw tool.
`peak_gpu_memory_gb` is the maximum per-device used GPU memory observed during the
measured interval, converted to decimal GB; also retain all per-device peaks and
their sum in extra fields. A polling peak is a lower bound if brief peaks are missed.

For in-process PyTorch instrumentation, synchronize and reset allocator peak
counters after loading/warmup, then synchronize and record both allocated and
reserved peaks. Those counters are **not total GPU memory** and miss other
processes/custom allocators; use distinct fields. A client process's CUDA allocator
counters cannot measure a remote vLLM server. vLLM often preallocates KV cache up
to its utilization budget, so near-equal device usage need not imply equal weight
memory. Report weight/KV/runtime components and available KV capacity if measurable.

## Loss, perplexity, and task quality

Reuse `paloma` or `uncheatable` rolling likelihood from `evals/chonk_vllm.py`
and the native task groups in `evals/kda_120b_chonk.py`. Confirm that the custom
server implements the required likelihood API before a full run; matching a
generation API alone does not establish loss support. Pin the corpus revision,
split, subset, tokenization, BOS handling, context windows/stride, attention masks,
and reduction. Keep calibration documents disjoint from evaluation documents.

Record loss only when the raw source explicitly reports mean negative log
likelihood in **natural logarithms per scored token**. Compute corpus loss as
`sum(token negative log likelihood) / number of scored tokens`, excluding padding
and masked tokens; perplexity is `exp(loss)` for that same tokenizer/corpus.
Paloma task aggregates may use different weighting; inspect the pinned task's
metric semantics before populating the generic fields. Do not take the mean of
batch perplexities or reinterpret accuracy, normalized likelihood, bits/byte, or
Uncheatable category averages as token loss/perplexity. Store those native metrics
under their original names, and leave unavailable `loss`/`perplexity` null.

The default English few-shot task suite measures task quality, not corpus loss.
Run separate loss and generation throughput workloads; preserve checkpoint and
quantization identity between them. Native Paloma/RULER recipes request more
nodes than the English baseline. Budget those allocations separately.

## Model storage and runtime

Inventory the actual deployed weight shards plus scales/zero-points/index bytes,
excluding tokenizer files, optimizer/RNG state, caches and duplicate copies.
`model_size_gb = total weight representation bytes / 1e9`. Record logical file
lengths separately from physical allocated blocks when compression/sparse files or
hardlinks matter. Avoid double-counting shared files. Online FP8 does not create a
smaller on-disk checkpoint: its source storage remains the original HF weights.

`runtime_seconds` is the timed measured-workload interval, excluding image pull,
conversion, loading, compilation and warmup; report these additional costs in
separate fields, along with SLURM elapsed allocation time. Preserve one record per
repetition and method. Validate completed records against `results.schema.json`
with a JSON Schema 2020-12 validator (a reporting-tool dependency, not required by
the GPU runtime). The checked-in template deliberately contains no observations.
