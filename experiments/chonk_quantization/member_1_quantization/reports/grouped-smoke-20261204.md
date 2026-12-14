# Grouped FP8/MXFP4 runtime smoke test (2026-12-04)

**All 37 grouped artifacts load in vLLM and generate.** Data: [grouped-smoke-20261204.json](grouped-smoke-20261204.json).

## Setup

| Item | Value |
| --- | --- |
| Runtime | vLLM `0.28.0+apertus2.200556e64`, torch `2.13.0a0`, compressed-tensors `0.17.0` (pinned Apertus2 image) |
| Server | 1 node, 4 GH200, DP=4 x EP, `allgather_reducescatter`, 4096 context, 8 sequences, triton MoE backend (same as the BF16 benchmark) |
| Script | [smoke_grouped.sbatch](../smoke_grouped.sbatch), client `smoke_client.py`, summary [summarize_grouped_smoke.py](../summarize_grouped_smoke.py) |
| Jobs (`debug`) | 4100914, 4100915 (native), 4102039, 4102040, 4102447 (adapter), 4103104, 4103390 (reruns) |
| Check per variant | server becomes healthy; 4 greedy generations; prompt log-likelihood on 5 short texts (english, german, code, math, factual), 199 scored tokens |

## How each variant was served

| Path | Variants | What happens |
| --- | --- | --- |
| `native` (15) | `baseline-bf16`, `moe_shared_*`, `moe_latent_*`, `attention_*` | The artifact directory is served as is. FP8 runs `CompressedTensorsW8A16Fp8`; MXFP4 runs `CompressedTensorsW4A4Mxfp4` with the Marlin MXFP4 kernel (weight-only on Hopper). |
| `dequantize_on_load_bf16` (22) | `moe_router`, `moe_expert_input`, `moe_expert_output`, all `kda_*` | Served from a runtime view ([prepare_dequant_views.py](../prepare_dequant_views.py)): symlinks to the unchanged weights, a config without `quantization_config`, and a tensor map. [vllm_shim](../vllm_shim/) decodes those tensors to BF16 on the GPU while loading. |

**The adapter path is quality-equivalent, not performance-representative.** The weights the model computes with are exactly
the quantized values (MXFP4 decodes bit-exactly; FP8 adds one BF16 rounding of `q * scale`), with BF16 activations, as a
weight-only kernel would. But the weights sit in memory as BF16, so these 22 variants show no memory saving and no kernel speed.
For Member 3's runtime numbers, real quantized loaders are still needed for those groups.

## Two problems found in the pinned vLLM and how they were handled

1. **Weight-only block FP8 crashes on load (vLLM bug).** `CompressedTensors.get_scheme` sets
   `is_static_input_scheme = input_quant and not input_quant.dynamic`, which is `None` when `input_activations` is null;
   `CompressedTensorsW8A16Fp8` then fails `assert self.is_static_input_scheme is False`. The shim coerces it to `bool`.
   All 6 native FP8 variants need this. The artifacts are correct; the fix belongs in vLLM.
2. **Load timeout.** vLLM waits 600 s (`VLLM_ENGINE_READY_TIMEOUT_S`) for the engines. A normal load of this model takes
   500-630 s, and decoding ~20k routed-expert FP8 tensors takes longer. Four first attempts timed out
   (`moe_expert_input-fp8`, `moe_expert_output-fp8`, `kda_gate_output-fp8`, `kda_output-fp4`). All passed on rerun with
   1800 s, which is now the script default. No other failure occurred.

## Results

Baseline pooled mean NLL: **1.4533**. Token IDs were identical to the baseline for every variant.

| Variant | Path | Healthy after (s) | Mean NLL | Δ vs BF16 | Greedy = BF16 |
| --- | --- | ---: | ---: | ---: | ---: |
| `baseline-bf16` | native | 600 | 1.4533 | 0 | 4/4 |
| `moe_router-fp8` | adapter | 530 | 1.4513 | -0.0020 | 4/4 |
| `moe_router-fp4` | adapter | 540 | 1.4496 | -0.0037 | 3/4 |
| `moe_shared_input-fp8` | native | 550 | 1.4494 | -0.0039 | 3/4 |
| `moe_shared_input-fp4` | native | 530 | 1.4567 | +0.0034 | 2/4 |
| `moe_shared_output-fp8` | native | 590 | 1.4498 | -0.0035 | 4/4 |
| `moe_shared_output-fp4` | native | 550 | 1.4534 | +0.0000 | 1/4 |
| `moe_expert_input-fp8` | adapter | 910 | 1.4503 | -0.0030 | 4/4 |
| `moe_expert_input-fp4` | adapter | 500 | 1.4480 | -0.0053 | 3/4 |
| `moe_expert_output-fp8` | adapter | 820 | 1.4497 | -0.0036 | 3/4 |
| `moe_expert_output-fp4` | adapter | 550 | 1.4540 | +0.0007 | 4/4 |
| `moe_latent_down-fp8` | native | 530 | 1.4489 | -0.0044 | 4/4 |
| `moe_latent_down-fp4` | native | 530 | 1.4521 | -0.0012 | 2/4 |
| `moe_latent_up-fp8` | native | 630 | 1.4466 | -0.0068 | 3/4 |
| `moe_latent_up-fp4` | native | 570 | 1.4474 | -0.0059 | 3/4 |
| `attention_qkv-fp8` | native | 620 | 1.4518 | -0.0016 | 3/4 |
| `attention_qkv-fp4` | native | 540 | 1.4556 | +0.0023 | 4/4 |
| `attention_output-fp8` | native | 550 | 1.4541 | +0.0008 | 4/4 |
| `attention_output-fp4` | native | 550 | 1.4491 | -0.0042 | 3/4 |
| `attention_gate-fp8` | native | 590 | 1.4558 | +0.0025 | 4/4 |
| `attention_gate-fp4` | native | 620 | 1.4452 | -0.0082 | 3/4 |
| `kda_qkv-fp8` | adapter | 570 | 1.4562 | +0.0028 | 3/4 |
| `kda_qkv-fp4` | adapter | 550 | 1.4546 | +0.0013 | 2/4 |
| `kda_beta-fp8` | adapter | 620 | 1.4514 | -0.0020 | 4/4 |
| `kda_beta-fp4` | adapter | 520 | 1.4473 | -0.0060 | 4/4 |
| `kda_decay_input-fp8` | adapter | 540 | 1.4497 | -0.0036 | 4/4 |
| `kda_decay_input-fp4` | adapter | 510 | 1.4512 | -0.0021 | 4/4 |
| `kda_decay_output-fp8` | adapter | 540 | 1.4539 | +0.0006 | 4/4 |
| `kda_decay_output-fp4` | adapter | 550 | 1.4539 | +0.0006 | 4/4 |
| `kda_gate_input-fp8` | adapter | 540 | 1.4576 | +0.0042 | 4/4 |
| `kda_gate_input-fp4` | adapter | 500 | 1.4479 | -0.0055 | 4/4 |
| `kda_gate_output-fp8` | adapter | 560 | 1.4543 | +0.0010 | 4/4 |
| `kda_gate_output-fp4` | adapter | 570 | 1.4551 | +0.0018 | 4/4 |
| `kda_output-fp8` | adapter | 630 | 1.4510 | -0.0024 | 4/4 |
| `kda_output-fp4` | adapter | 530 | 1.4658 | **+0.0124** | 3/4 |
| `kda_convolution-fp8` | adapter | 630 | 1.4469 | -0.0064 | 3/4 |
| `kda_convolution-fp4` | adapter | 530 | 1.4684 | **+0.0150** | 2/4 |

## How to read this

- **This is a "does it run" check, not a quality result.** 199 tokens is far too few to rank variants. Most deltas are
  within ±0.008, about the same as the run-to-run spread of the baseline (1.4533 today, 1.4487 on 2026-12-02), and many are
  negative, which a 5-text sample makes meaningless.
- **Hints for Member 2.** The two largest increases, `kda_convolution-fp4` (+0.015) and `kda_output-fp4` (+0.012), are both
  KDA groups at FP4; `kda_convolution` also had the largest sampled FP4 weight error in the export report. Look at these first
  in the real quality runs.
- Greedy mismatches are expected for any weight change: one different early token changes the rest of the text.
  Every generation is in the JSON. None is empty, and lengths match the baseline closely. The first prompt
  ("The capital of Switzerland is") loops "...is Bern." in every variant including BF16: base-model behaviour, not damage.
- Load time is not a performance metric: it is dominated by reading 215 GB from shared storage.
