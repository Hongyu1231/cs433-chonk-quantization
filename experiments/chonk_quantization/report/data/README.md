# Sanitized publication data

`hf-bf16-control-20261119.json` is a small, path-sanitized publication summary
for the completed HF BF16 serving control. It was derived from the ignored
canonical summary and the three raw repetition JSON files under the local result
archive. The raw logs, internal paths, scheduler environment, and checkpoint
weights remain outside Git.

The file deliberately uses the `publication_summary` schema instead of claiming
to be a complete `results.schema.json` record. It keeps the three raw repetition
values and their SHA-256 hashes, then reports aggregate medians with explicit
scope. TTFT, end-to-end latency, and inter-token latency are medians of the three
per-repetition p50 values; they are not pooled percentiles. The 99.797172224 GB
memory value is a one-second sampled per-device peak over warmups and all three
repetitions and includes the preallocated KV cache. Loss, perplexity, native
mixed-precision quality, INT8, and INT4 remain unmeasured and are represented by
`null` or an explicit status.

To regenerate or audit this file, compare the listed raw filenames and hashes,
the canonical summary hash, and the frozen submitted-source snapshot hash against
the private result archive. Do not add absolute paths, usernames, endpoints,
secrets, model weights, or ad-hoc artifact identifiers to this public summary.

## Grouped WikiText-2 quality evaluation, 2026-12-08

[chonk-wikitext2-quality-20261208.json](chonk-wikitext2-quality-20261208.json)
contains the grouped BF16 baseline, all 36 FP8/MXFP4 results, and provenance
for the fixed corpus, runtime and scoring inputs. It contains SHA-256 digests
for the canonical quality records and the BF16 acceptance evidence. The
[CSV](chonk-wikitext2-quality-20261208.csv) and sensitivity figure
([PNG](chonk-wikitext2-quality-20261208.png), [SVG](chonk-wikitext2-quality-20261208.svg))
were generated from those results. See the [quality report](../04_quality_results.md)
for the evaluation protocol, comparison, and interpretation. The raw responses
and server logs are stored with the canonical results on CSCS.

## Grouped model size and native serving performance

[`grouped-member3-results.json`](grouped-member3-results.json) joins the 37
grouped export sizes to completed WikiText-2 quality results and native
performance measurements by artifact ID. It records 19 verified benchmark
archives, including a same-job BF16 control per archive.
[`grouped-performance-pilot-4131827.json`](grouped-performance-pilot-4131827.json)
records the initial values transcribed from the pilot summary and Slurm output.
The collector promotes a job to verified archive evidence only after checking
the manifest and raw repetition hashes, matching the serving and workload
settings to its BF16 control, and checking the loader evidence.
[Collection instructions](../../member_3_performance/PILOT.md)

Use the `archive_file` and `archive_sha256` fields of all 19
`performance_jobs` records to select and verify the input archives. Raw
archives are under `experiments/chonk_quantization/results` in the Member 3
checkout. The original run directories on Clariden are under
`$SCRATCH/tmp/chonk-quantization/member3-pilot/<job_id>`.

Generate the throughput/loss and GPU-memory/loss scatter plots from the
combined results with Matplotlib. The final figures are
[`throughput-vs-loss.png`](throughput-vs-loss.png) and
[`memory-vs-loss.png`](memory-vs-loss.png):

```bash
python -m experiments.chonk_quantization.member_3_performance.plot_tradeoffs \
  experiments/chonk_quantization/report/data/grouped-member3-results.json \
  experiments/chonk_quantization/results/tradeoff-plots
```

Every point uses the verified native candidate and its same-job BF16 control.
Loss is the signed change in mean WikiText-2 negative log-likelihood.
Peak-memory savings use the sampled per-device maximum including preallocated
KV cache. If a variant has multiple verified jobs, the two relative metrics
are medians of its same-job comparisons.
