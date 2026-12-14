# Grouped Chonk weight sizes

Source: Member 1 grouped export job `4100687`, producer commit `19056e7f0ce1a70689da237542bdbdd06570df48`. Smoke paths and job IDs come from the December 4 smoke summary.

Logical weight size is the sum of serialized tensor payload bytes, including
quantization scales. Each artifact uses the same definition as baseline-bf16.
Shard headers, index and tokenizer bytes are excluded. GB uses 10^9 bytes.
Saved bytes are baseline bytes minus variant bytes. Percent uses BF16 as
the denominator and is rounded to six decimal places.

| Variant | Artifact ID | Format | Logical bytes | Logical GB | Saved bytes | Saved % | Smoke path | Smoke job |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `baseline-bf16` | `chonk-c741618e722b-baseline-bf16-19aa89d2` | bf16 | 216537179792 | 216.537179792 | 0 | 0.000000 | native | 4100914 |
| `moe_shared_input-fp8` | `chonk-c741618e722b-moe_shared_input-fp8-19aa89d2` | fp8_e4m3fn | 216000570992 | 216.000570992 | 536608800 | 0.247814 | native | 4100914 |
| `moe_shared_input-fp4` | `chonk-c741618e722b-moe_shared_input-fp4-19aa89d2` | mxfp4_e2m1 | 215748843152 | 215.748843152 | 788336640 | 0.364065 | native | 4100914 |
| `moe_shared_output-fp8` | `chonk-c741618e722b-moe_shared_output-fp8-19aa89d2` | fp8_e4m3fn | 216268875392 | 216.268875392 | 268304400 | 0.123907 | native | 4100915 |
| `moe_shared_output-fp4` | `chonk-c741618e722b-moe_shared_output-fp4-19aa89d2` | mxfp4_e2m1 | 216143011472 | 216.143011472 | 394168320 | 0.182033 | native | 4100915 |
| `moe_router-fp8` | `chonk-c741618e722b-moe_router-fp8-19aa89d2` | fp8_e4m3fn | 216501405872 | 216.501405872 | 35773920 | 0.016521 | dequantize_on_load_bf16 | 4102039 |
| `moe_router-fp4` | `chonk-c741618e722b-moe_router-fp4-19aa89d2` | mxfp4_e2m1 | 216484624016 | 216.484624016 | 52555776 | 0.024271 | dequantize_on_load_bf16 | 4102039 |
| `moe_latent_down-fp8` | `chonk-c741618e722b-moe_latent_down-fp8-19aa89d2` | fp8_e4m3fn | 216286762352 | 216.286762352 | 250417440 | 0.115646 | native | 4100914 |
| `moe_latent_down-fp4` | `chonk-c741618e722b-moe_latent_down-fp4-19aa89d2` | mxfp4_e2m1 | 216169289360 | 216.169289360 | 367890432 | 0.169897 | native | 4100914 |
| `moe_expert_input-fp8` | `chonk-c741618e722b-moe_expert_input-fp8-19aa89d2` | fp8_e4m3fn | 147851253392 | 147.851253392 | 68685926400 | 31.720154 | dequantize_on_load_bf16 | 4103104 |
| `moe_expert_input-fp4` | `chonk-c741618e722b-moe_expert_input-fp4-19aa89d2` | mxfp4_e2m1 | 115630089872 | 115.630089872 | 100907089920 | 46.600353 | dequantize_on_load_bf16 | 4102039 |
| `moe_expert_output-fp8` | `chonk-c741618e722b-moe_expert_output-fp8-19aa89d2` | fp8_e4m3fn | 182194216592 | 182.194216592 | 34342963200 | 15.860077 | dequantize_on_load_bf16 | 4103104 |
| `moe_expert_output-fp4` | `chonk-c741618e722b-moe_expert_output-fp4-19aa89d2` | mxfp4_e2m1 | 166083634832 | 166.083634832 | 50453544960 | 23.300176 | dequantize_on_load_bf16 | 4102040 |
| `moe_latent_up-fp8` | `chonk-c741618e722b-moe_latent_up-fp8-19aa89d2` | fp8_e4m3fn | 216286762352 | 216.286762352 | 250417440 | 0.115646 | native | 4100915 |
| `moe_latent_up-fp4` | `chonk-c741618e722b-moe_latent_up-fp4-19aa89d2` | mxfp4_e2m1 | 216169289360 | 216.169289360 | 367890432 | 0.169897 | native | 4100915 |
| `attention_qkv-fp8` | `chonk-c741618e722b-attention_qkv-fp8-19aa89d2` | fp8_e4m3fn | 216325288112 | 216.325288112 | 211891680 | 0.097855 | native | 4100914 |
| `attention_qkv-fp4` | `chonk-c741618e722b-attention_qkv-fp4-19aa89d2` | mxfp4_e2m1 | 216225887888 | 216.225887888 | 311291904 | 0.143759 | native | 4100914 |
| `attention_output-fp8` | `chonk-c741618e722b-attention_output-fp8-19aa89d2` | fp8_e4m3fn | 216395918672 | 216.395918672 | 141261120 | 0.065236 | native | 4100915 |
| `attention_output-fp4` | `chonk-c741618e722b-attention_output-fp4-19aa89d2` | mxfp4_e2m1 | 216329651856 | 216.329651856 | 207527936 | 0.095839 | native | 4100915 |
| `attention_gate-fp8` | `chonk-c741618e722b-attention_gate-fp8-19aa89d2` | fp8_e4m3fn | 216395918672 | 216.395918672 | 141261120 | 0.065236 | native | 4100915 |
| `attention_gate-fp4` | `chonk-c741618e722b-attention_gate-fp4-19aa89d2` | mxfp4_e2m1 | 216329651856 | 216.329651856 | 207527936 | 0.095839 | native | 4100915 |
| `kda_qkv-fp8` | `chonk-c741618e722b-kda_qkv-fp8-19aa89d2` | fp8_e4m3fn | 215342881232 | 215.342881232 | 1194298560 | 0.551544 | dequantize_on_load_bf16 | 4102039 |
| `kda_qkv-fp4` | `chonk-c741618e722b-kda_qkv-fp4-19aa89d2` | mxfp4_e2m1 | 214782625424 | 214.782625424 | 1754554368 | 0.810279 | dequantize_on_load_bf16 | 4102039 |
| `kda_beta-fp8` | `chonk-c741618e722b-kda_beta-fp8-19aa89d2` | fp8_e4m3fn | 216534072352 | 216.534072352 | 3107440 | 0.001435 | dequantize_on_load_bf16 | 4102039 |
| `kda_beta-fp4` | `chonk-c741618e722b-kda_beta-fp4-19aa89d2` | mxfp4_e2m1 | 216532610640 | 216.532610640 | 4569152 | 0.002110 | dequantize_on_load_bf16 | 4102040 |
| `kda_decay_input-fp8` | `chonk-c741618e722b-kda_decay_input-fp8-19aa89d2` | fp8_e4m3fn | 216522961952 | 216.522961952 | 14217840 | 0.006566 | dequantize_on_load_bf16 | 4102040 |
| `kda_decay_input-fp4` | `chonk-c741618e722b-kda_decay_input-fp4-19aa89d2` | mxfp4_e2m1 | 216516292240 | 216.516292240 | 20887552 | 0.009646 | dequantize_on_load_bf16 | 4102040 |
| `kda_decay_output-fp8` | `chonk-c741618e722b-kda_decay_output-fp8-19aa89d2` | fp8_e4m3fn | 216522961952 | 216.522961952 | 14217840 | 0.006566 | dequantize_on_load_bf16 | 4102040 |
| `kda_decay_output-fp4` | `chonk-c741618e722b-kda_decay_output-fp4-19aa89d2` | mxfp4_e2m1 | 216516292240 | 216.516292240 | 20887552 | 0.009646 | dequantize_on_load_bf16 | 4102447 |
| `kda_gate_input-fp8` | `chonk-c741618e722b-kda_gate_input-fp8-19aa89d2` | fp8_e4m3fn | 216522961952 | 216.522961952 | 14217840 | 0.006566 | dequantize_on_load_bf16 | 4102447 |
| `kda_gate_input-fp4` | `chonk-c741618e722b-kda_gate_input-fp4-19aa89d2` | mxfp4_e2m1 | 216516292240 | 216.516292240 | 20887552 | 0.009646 | dequantize_on_load_bf16 | 4102447 |
| `kda_gate_output-fp8` | `chonk-c741618e722b-kda_gate_output-fp8-19aa89d2` | fp8_e4m3fn | 216522961952 | 216.522961952 | 14217840 | 0.006566 | dequantize_on_load_bf16 | 4103390 |
| `kda_gate_output-fp4` | `chonk-c741618e722b-kda_gate_output-fp4-19aa89d2` | mxfp4_e2m1 | 216516292240 | 216.516292240 | 20887552 | 0.009646 | dequantize_on_load_bf16 | 4102447 |
| `kda_output-fp8` | `chonk-c741618e722b-kda_output-fp8-19aa89d2` | fp8_e4m3fn | 216139080272 | 216.139080272 | 398099520 | 0.183848 | dequantize_on_load_bf16 | 4102447 |
| `kda_output-fp4` | `chonk-c741618e722b-kda_output-fp4-19aa89d2` | mxfp4_e2m1 | 215952328336 | 215.952328336 | 584851456 | 0.270093 | dequantize_on_load_bf16 | 4103390 |
| `kda_convolution-fp8` | `chonk-c741618e722b-kda_convolution-fp8-19aa89d2` | fp8_e4m3fn | 216535856960 | 216.535856960 | 1322832 | 0.000611 | dequantize_on_load_bf16 | 4102039 |
| `kda_convolution-fp4` | `chonk-c741618e722b-kda_convolution-fp4-19aa89d2` | mxfp4_e2m1 | 216535513232 | 216.535513232 | 1666560 | 0.000770 | dequantize_on_load_bf16 | 4102039 |
