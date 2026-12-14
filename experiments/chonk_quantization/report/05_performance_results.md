# 5. Performance results — primary editor Member 3

## 5.1 Metric definitions

Use the definitions in [`measurement_protocol.md`](../measurement_protocol.md).
At minimum record generated-output throughput, TTFT, inter-token latency (ITL),
end-to-end latency, per-device peak GPU memory, logical weight storage, model
loading/ready time, measured-workload duration, and total SLURM elapsed time.
State whether each value is a median, percentile, mean, range, or sampled peak.
Do not compare a pooled percentile with a median of repetition percentiles.

## 5.2 Results table

The [37-variant weight-size table](../member_3_performance/model_sizes.md)
reports exact tensor payload bytes, including scales. The BF16 export contains
216,537,179,792 bytes. The main reductions come from routed experts, including
100,907,089,920 bytes (46.600353%) for `moe_expert_input-fp4`. That variant's
smoke loader dequantizes to BF16 on load. Native low-precision performance for
those routed-expert groups requires measurement with a compatible loader.

The hard-linked export root and its descendants occupied **380,556,472,320
allocated bytes** (380.56 GB or 354.42 GiB) on Clariden. A single
`du --block-size=1 --summarize` pass counted each hard-linked file once.
The separate sum of newly written shard file lengths is 163,188,127,032
bytes, excluding the shared bank. GPU memory is measured independently
during inference. [Storage evidence](data/grouped-sweep-20261209.json)

The [first matched pilot](../member_3_performance/PILOT.md) completed in Slurm
job `4131827` with 31m54s elapsed on one node with four GH200 GPUs. Each
variant completed three repetitions of 128 measured requests and generated
16,384 output tokens per repetition. The archived raw JSON, manifests and GPU
sampling logs passed hash verification. The source commit was `5ffb9cc`.
Throughput and latency values are medians of three repetition statistics.
[Verified repetitions and provenance](data/grouped-member3-results.json)
[Size, quality, and performance comparison](data/grouped-member3-comparison.md)

| Variant | Output tok/s | TTFT p50 (ms) | ITL p50 (ms) | E2E p50 (ms) | E2E p95 (ms) | Sampled peak GB/device | Logical weight GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline-bf16` | 225.14 | 1,080.44 | 13.36 | 4,549.10 | 5,329.93 | 93.35 | 216.537179792 |
| `attention_qkv-fp8` | 256.88 | 1,075.28 | 13.38 | 3,944.99 | 4,618.65 | 92.89 | 216.325288112 |
| FP8 change relative to BF16 | +14.10% | −0.48% | +0.16% | −13.28% | −13.35% | −0.49% | −0.097855% |

The FP8 server log identifies the native compressed-tensors path and the
W8A16 FP8 shim. The attention linear kernel remains unconfirmed. The sampled
GPU peaks include the preallocated KV cache. vLLM reported 392.63 s for BF16
and 450.74 s for FP8 model loading on worker DP0/EP0. Startup to health took
596.12 s and 600.19 s, respectively. Startup order and storage effects can
influence these timings.

The MXFP4 validation job `4143897` completed in 31m05s and passed the same
archive checks. Its server log selected `MarlinMxFp4LinearKernel` for MXFP4
GEMM. On that job's node, `attention_qkv-fp4` delivered 231.22 output tok/s
against its BF16 control's 235.64 (−1.88%). The p50 TTFT was 960.07 ms
against 1,047.41 ms. End-to-end p50 was 4,455.83 ms against 4,313.44 ms,
and sampled peak memory was 92.85 GB against 94.54 GB. Each variant uses
its own job's BF16 denominator for comparisons.

## 5.3 Workload and variability

Each repetition used 16 warmups followed by 128 measured requests, with 3,968
random input tokens, 128 output tokens, EOS ignored, concurrency capped at
eight, and seed 1234. Prefix caching was disabled. This measures fixed-load
serving performance. The BF16 throughput ranged from 222.15 to 244.67 tok/s.
FP8 ranged from 244.16 to 320.09 tok/s. The ranges overlap slightly, and the
pilot used one allocation with BF16 loaded before FP8.

## 5.4 Comparison

Each additional native batch includes BF16 on the same node with the same
serving settings. The historical
[four-node BF16 benchmark](../../../docs/benchmark_2026-11-19.md) documents
the workload origin and is reported separately.

The thirteen remaining native variants were submitted at source commit
`a5fa644`. Job `4143897` benchmarks the first MXFP4 candidate against BF16.
Array `4143910` covers the other 12 variants in six batches. The MXFP4 validation
dependency cleared when job `4143897` completed, and the array throttle was
raised from one to six. The scheduler can backfill each batch into a 65- to
90-minute slot on `normal` or `preemptable`. Each batch retains its own
exclusive node and BF16 control. [Submission record](data/grouped-sweep-20261209.json)

Tasks 2 and 6 finished, and their archives passed verification. Tasks 1, 3,
4, and 5 were preempted and subsequently completed in array `4154081` on
`normal`. Job `4154082` completed the two KDA output comparisons. Jobs
`4166569` and `4166571` added the four KDA gate comparisons. Across
19 verified jobs, the benchmark covers all 36 low-precision variants with
19 same-job BF16 controls and 165 total repetitions.
Jobs `4167795`, `4167797` and `4167799` added packed KDA convolution,
MoE router and MXFP4 routed-expert comparisons.

The 22 adapter variants ran the quality benchmark through dequantize-on-load
BF16. A subsequent native smoke test in job `4151037` confirmed direct
compressed-tensors loading and generation for both `kda_output-fp8` and
`kda_output-fp4`. The MXFP4 log selected `MarlinMxFp4LinearKernel`. The
22 adapter-evaluated variants pair native serving performance with
BF16-on-load WikiText-2 loss measurements for the same artifacts. The
split KDA benchmark attempts
`4167789`, `4167791` and `4167793` failed while initializing the BF16
control, with missing Triton cubin files and a key mismatch in the AOT
compiled callable. Retries `4168451`, `4168453` and `4168457` used
separate compiler caches per configuration and passed archive verification.
Jobs `4168459` and `4168461` benchmarked KDA decay output and FP8 routed
experts after smoke validation in `4167818` and `4167816`, respectively.
[KDA native smoke evidence](data/kda-output-native-smoke-4151037.json)
[Remaining loader validation](../member_3_performance/NATIVE_LOADER.md)

A source check of Swiss AI's `apertus2/v0.31.0` branch
(`db8f590`) found that the model still requests FP32 computation for the
MoE router and uses a custom packed KDA convolution loader. The
compressed-tensors fused MoE implementation still requires matching schemes
for the gate, up and down expert projections. This version is therefore
insufficient for the complete set of native measurements. Other individual
KDA projection paths would still need artifact-load and kernel verification
before benchmarking.
[Apertus2 model source](https://github.com/swiss-ai/vllm/blob/db8f590be25fcecac0c5fa7788f14291bcc0b4b5/vllm/model_executor/models/apertus2.py) ·
[Compressed-tensors MoE source](https://github.com/swiss-ai/vllm/blob/db8f590be25fcecac0c5fa7788f14291bcc0b4b5/vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe.py)

## 5.5 Throughput and memory versus quality

Sixteen of the 36 native low-precision variants increased median throughput
relative to same-job BF16. Changes ranged from −62.28% for MoE expert input FP8
to +43.79% for MoE shared output MXFP4. Every measured variant lowered sampled
peak device memory, by 0.01% to 1.83%. This is sampled peak device usage
including vLLM's preallocated KV cache, so it captures a different quantity
from the reduction in serialized weights or resident model weights.

KDA gate input throughput fell by 7.69% in FP8 and 7.39% in MXFP4.
KDA gate output throughput increased by 1.94% in FP8 and 1.60% in MXFP4.
Peak device memory savings across these four variants were 1.74%–1.80%.

MoE router throughput rose by 24.57% in FP8 and 25.39% in MXFP4. KDA
convolution gained 37.39% in FP8 and lost 3.03% in MXFP4. MXFP4 routed
expert input and output reduced throughput by 46.81% and 39.73%. The FP8
variants reduced throughput by 62.28% and 23.33%. These results apply to
the packed Triton implementation, which decodes weight tiles inside the
GEMM and uses BF16 tensor-core dot products. KDA QKV FP8 and MXFP4
increased throughput by 3.42% and 9.13%, while KDA decay output reduced it
by 24.83% and 16.24%, respectively.

The largest throughput gain was an observed workload result with
between-repetition variation. For MoE shared output MXFP4, throughput was
220.34, 321.52 and 319.21 tok/s, against 215.87, 222.00 and 243.76 tok/s in
its matched BF16 control. A single paired job per variant limits inference
about run-to-run variability. [Per-repetition data](data/grouped-member3-results.json)

![Generated-token throughput change versus loss degradation](data/throughput-vs-loss.png)

![Sampled peak GPU memory savings versus loss degradation](data/memory-vs-loss.png)
