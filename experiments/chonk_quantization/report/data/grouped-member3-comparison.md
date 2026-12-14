# Grouped Chonk model comparison

Throughput change and peak GPU memory savings use the BF16 control from the same Slurm job.
The BF16 row shows the first verified control. The JSON retains all controls
and all raw repetition hashes. Quality metrics use the same 264,526
WikiText-2 validation tokens for every variant.
[Full results and artifact IDs](grouped-member3-results.json)

| Variant | Weight GB | Mean NLL | Δ NLL | Perplexity | Quality loader | Performance loader | Output tok/s | Throughput change | GPU peak GB | GPU memory saved | Job |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| `baseline-bf16` | 216.537179792 | 1.639230 | +0.000000 | 5.151202 | Native | Native | 225.14 | +0.00% | 93.35 | 0.00% | `4131827` |
| `moe_shared_input-fp8` | 216.000570992 | 1.639367 | +0.000137 | 5.151909 | Native | Native | 255.06 | -23.01% | 92.88 | 1.73% | `4154081` |
| `moe_shared_input-fp4` | 215.748843152 | 1.642160 | +0.002930 | 5.166316 | Native | Native | 266.52 | -19.55% | 92.86 | 1.76% | `4154081` |
| `moe_shared_output-fp8` | 216.268875392 | 1.639314 | +0.000084 | 5.151635 | Native | Native | 225.28 | +1.48% | 92.88 | 1.76% | `4143910` |
| `moe_shared_output-fp4` | 216.143011472 | 1.641063 | +0.001833 | 5.160654 | Native | Native | 319.21 | +43.79% | 92.86 | 1.78% | `4143910` |
| `moe_router-fp8` | 216.501405872 | 1.639728 | +0.000498 | 5.153766 | BF16 on load | moe_router | 302.13 | +24.57% | 92.97 | 1.76% | `4167797` |
| `moe_router-fp4` | 216.484624016 | 1.643937 | +0.004707 | 5.175507 | BF16 on load | moe_router | 304.12 | +25.39% | 92.90 | 1.83% | `4167797` |
| `moe_latent_down-fp8` | 216.286762352 | 1.639400 | +0.000170 | 5.152077 | Native | Native | 203.28 | -12.57% | 92.87 | 1.75% | `4155979` |
| `moe_latent_down-fp4` | 216.169289360 | 1.642914 | +0.003683 | 5.170211 | Native | Native | 277.11 | +19.18% | 92.82 | 1.80% | `4155979` |
| `moe_expert_input-fp8` | 147.851253392 | 1.639446 | +0.000215 | 5.152312 | BF16 on load | moe_experts | 92.96 | -62.28% | 93.31 | 0.01% | `4168461` |
| `moe_expert_input-fp4` | 115.630089872 | 1.641840 | +0.002610 | 5.164665 | BF16 on load | moe_experts | 158.25 | -46.81% | 92.84 | 1.78% | `4167799` |
| `moe_expert_output-fp8` | 182.194216592 | 1.639350 | +0.000120 | 5.151822 | BF16 on load | moe_experts | 188.98 | -23.33% | 93.29 | 0.03% | `4168461` |
| `moe_expert_output-fp4` | 166.083634832 | 1.640801 | +0.001571 | 5.159299 | BF16 on load | moe_experts | 179.30 | -39.73% | 92.83 | 1.79% | `4167799` |
| `moe_latent_up-fp8` | 216.286762352 | 1.639382 | +0.000152 | 5.151986 | Native | Native | 216.52 | -24.94% | 92.86 | 1.78% | `4155980` |
| `moe_latent_up-fp4` | 216.169289360 | 1.641296 | +0.002066 | 5.161854 | Native | Native | 276.08 | -4.30% | 92.82 | 1.82% | `4155980` |
| `attention_qkv-fp8` | 216.325288112 | 1.639349 | +0.000119 | 5.151813 | Native | Native | 256.88 | +14.10% | 92.89 | 0.49% | `4131827` |
| `attention_qkv-fp4` | 216.225887888 | 1.641374 | +0.002144 | 5.162260 | Native | Native | 231.22 | -1.88% | 92.85 | 1.80% | `4143897` |
| `attention_output-fp8` | 216.395918672 | 1.639244 | +0.000014 | 5.151275 | Native | Native | 253.29 | +2.86% | 92.88 | 1.74% | `4152874` |
| `attention_output-fp4` | 216.329651856 | 1.640965 | +0.001734 | 5.160145 | Native | Native | 234.95 | -4.58% | 92.84 | 1.77% | `4152874` |
| `attention_gate-fp8` | 216.395918672 | 1.639272 | +0.000041 | 5.151416 | Native | Native | 252.02 | +7.76% | 92.88 | 1.78% | `4155978` |
| `attention_gate-fp4` | 216.329651856 | 1.640217 | +0.000987 | 5.156288 | Native | Native | 314.88 | +34.63% | 92.87 | 1.78% | `4155978` |
| `kda_qkv-fp8` | 215.342881232 | 1.639313 | +0.000082 | 5.151627 | BF16 on load | kda_split | 227.75 | +3.42% | 93.28 | 0.06% | `4168451` |
| `kda_qkv-fp4` | 214.782625424 | 1.643326 | +0.004095 | 5.172342 | BF16 on load | kda_split | 240.33 | +9.13% | 93.29 | 0.05% | `4168451` |
| `kda_beta-fp8` | 216.534072352 | 1.639268 | +0.000038 | 5.151397 | BF16 on load | kda_split | 234.13 | +1.70% | 93.29 | 0.03% | `4168453` |
| `kda_beta-fp4` | 216.532610640 | 1.639289 | +0.000059 | 5.151504 | BF16 on load | kda_split | 230.96 | +0.33% | 93.28 | 0.04% | `4168453` |
| `kda_decay_input-fp8` | 216.522961952 | 1.639394 | +0.000164 | 5.152049 | BF16 on load | kda_split | 236.55 | -4.49% | 93.30 | 0.02% | `4168457` |
| `kda_decay_input-fp4` | 216.516292240 | 1.639347 | +0.000117 | 5.151805 | BF16 on load | kda_split | 232.47 | -6.14% | 93.29 | 0.02% | `4168457` |
| `kda_decay_output-fp8` | 216.522961952 | 1.639276 | +0.000046 | 5.151441 | BF16 on load | kda_decay_output | 229.64 | -24.83% | 93.32 | 0.01% | `4168459` |
| `kda_decay_output-fp4` | 216.516292240 | 1.639418 | +0.000188 | 5.152171 | BF16 on load | kda_decay_output | 255.87 | -16.24% | 93.30 | 0.04% | `4168459` |
| `kda_gate_input-fp8` | 216.522961952 | 1.639310 | +0.000080 | 5.151616 | BF16 on load | Native | 208.50 | -7.69% | 92.88 | 1.74% | `4166569` |
| `kda_gate_input-fp4` | 216.516292240 | 1.639574 | +0.000344 | 5.152975 | BF16 on load | Native | 209.17 | -7.39% | 92.85 | 1.77% | `4166569` |
| `kda_gate_output-fp8` | 216.522961952 | 1.639233 | +0.000003 | 5.151219 | BF16 on load | Native | 206.19 | +1.94% | 92.89 | 1.76% | `4166571` |
| `kda_gate_output-fp4` | 216.516292240 | 1.639354 | +0.000123 | 5.151839 | BF16 on load | Native | 205.50 | +1.60% | 92.86 | 1.80% | `4166571` |
| `kda_output-fp8` | 216.139080272 | 1.639159 | -0.000071 | 5.150836 | BF16 on load | Native | 248.22 | -23.75% | 92.85 | 1.78% | `4154082` |
| `kda_output-fp4` | 215.952328336 | 1.643371 | +0.004141 | 5.172578 | BF16 on load | Native | 237.05 | -27.18% | 92.83 | 1.81% | `4154082` |
| `kda_convolution-fp8` | 216.535856960 | 1.639558 | +0.000328 | 5.152892 | BF16 on load | kda_convolution | 338.81 | +37.39% | 92.88 | 1.74% | `4167795` |
| `kda_convolution-fp4` | 216.535513232 | 1.649330 | +0.010100 | 5.203491 | BF16 on load | kda_convolution | 239.13 | -3.03% | 92.88 | 1.73% | `4167795` |
