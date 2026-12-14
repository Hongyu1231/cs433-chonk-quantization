# 3. Experimental setup — primary editor Member 3

## 3.1 Hardware and scheduler

| Field | Value/evidence |
| --- | --- |
| Cluster and node type | CSCS Clariden, NVIDIA GH200 |
| Nodes/GPUs per run | One node, four GPUs |
| Parallelism (TP/DP/EP/AGRS) | TP 1, DP 4, EP enabled, allgather/reduce-scatter |
| Slurm account/partition | `infra01` / `debug`, `normal`, or `preemptable` as recorded per job |
| Job IDs and elapsed allocations | Pilot `4131827` and eight further successful allocations, with four interrupted attempts retained separately |
| Memory polling interval/scope | Once per second per GPU, from server health through warmups and all repetitions |

Keep the exact accounting output in provenance and link the sanitized result
record. Do not include personal SSH configuration, tokens, or private paths that
the team does not need.

## 3.2 Software and model setup

The pilot used the grouped HF export of `base-iter-0059604`, the BF16
baseline's tokenizer for both variants, and the pinned Apertus2 container
running vLLM `0.28.0+apertus2.200556e64`. Both variants used BF16
activations, context length 4,096, at most eight sequences and 512 batched
tokens per engine, and disabled prefix caching. The FP8 variant used the
compressed-tensors path with the Member 1 W8A16 shim.
[Serving configuration](../member_3_performance/PILOT.md)

The native sweep retained the same pinned runtime, matching server parameters
and workload within each allocation. The [verified result records](data/grouped-member3-results.json)
give each executed commit and image digest, while the
[scheduler record](data/grouped-sweep-20261209.json) accounts for the
preempted attempts and replacements.

The completed HF BF16 control's exact versions and source hashes are in the
[run report](../../../docs/benchmark_2026-11-19.md) and its provenance directory.
Copy values from those files rather than retyping from memory.

## 3.3 Workloads and controls

Performance uses vLLM's synthetic fixed-length random requests. The BF16 and
FP8 settings and metrics are specified in the
[performance results](05_performance_results.md). Member 2's quality workload
scores all 60 WikiText-2 raw validation articles under a fixed rolling
likelihood protocol. Results are joined by artifact ID.
[Quality results](https://github.com/Hongyu1231/apertus2_experiments_cs433/blob/49c50b4f2e5d024aafbc232510259c464c64f730/experiments/chonk_quantization/report/04_quality_results.md)

## 3.4 Reproducibility handoff

Member 3 fills this checklist for every completed run:

- [ ] `variant_id`, `artifact_id`, and unique `run_id` recorded;
- [ ] manifest/config/EDF/lock/source hashes recorded;
- [ ] raw JSON, logs, GPU memory samples, and SLURM accounting retained;
- [ ] result records validate against `../results.schema.json`;
- [ ] run report values match the canonical summary;
- [ ] no job remains running after owned-process cleanup.
