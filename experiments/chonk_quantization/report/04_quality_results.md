# 4. Quality evaluation

## 4.1 Evaluation protocol

We evaluated the grouped HF BF16 control plus 18 FP8 E4M3FN and 18 MXFP4 E2M1
single-group variants on all 60 articles of the WikiText-2 raw validation split.
Each artifact was scored once. All 37 runs scored the same 264,526 target
tokens using the same source weight bank, tokenizer, and pinned Apertus2 vLLM
image. The grouped artifacts used calibration-free round-to-nearest
quantization. The dataset revision, tokenizer hash, runtime versions, and
input hashes are recorded in the published result metadata.
[Dataset protocol](../member_2_evaluation/dataset_protocol.md) ·
[Result metadata](data/chonk-wikitext2-quality-20261208.json)

Articles were encoded independently with no injected BOS, EOS, or padding.
We masked the first token of each article, rolled over at most 4,095 prompt
tokens with a stride of 2,048, and scored each remaining token once. The
runtime had a 4,096-token limit, reserving one token for the completion call.
The BF16 rolling-likelihood probe passed with 4,102 scored targets.
[Likelihood acceptance](../member_2_evaluation/acceptance_checklist.md) ·
[Probe provenance](data/chonk-wikitext2-quality-20261208.json)

## 4.2 Metrics

We summed the negative natural log probabilities of the observed tokens before
dividing by the shared token count. Perplexity is the exponential of this mean
NLL. Sensitivity is the increase in mean token NLL relative to the matched
grouped BF16 baseline, measured in nats per token.

## 4.3 Results

The BF16 control had mean NLL **1.639230** and perplexity **5.151202**. The
table shows the largest losses at each precision. The complete 37-model table
includes all signed differences and the rank within each precision.
[Complete results CSV](data/chonk-wikitext2-quality-20261208.csv)

| Precision | Weight group | Mean NLL | Δ NLL (nats/token) | Δ perplexity (%) |
| --- | --- | ---: | ---: | ---: |
| MXFP4 | KDA convolution | 1.649330 | +0.010100 | +1.0151 |
| MXFP4 | MoE router | 1.643937 | +0.004707 | +0.4718 |
| MXFP4 | KDA output | 1.643371 | +0.004141 | +0.4150 |
| FP8 | MoE router | 1.639728 | +0.000498 | +0.0498 |
| FP8 | KDA convolution | 1.639558 | +0.000328 | +0.0328 |
| FP8 | MoE expert input | 1.639446 | +0.000215 | +0.0215 |

![Change in mean NLL for each one-group FP8 and MXFP4 variant](data/chonk-wikitext2-quality-20261208.png)

[Vector figure](data/chonk-wikitext2-quality-20261208.svg)

## 4.4 Interpretation

MXFP4 increased NLL more than FP8 for 17 of the 18 groups. KDA decay input
was the exception, with ΔNLL +0.000117 for MXFP4 and +0.000164 for FP8. KDA
convolution and the MoE router ranked in the top two most affected groups at
both precisions. Across groups, median ΔNLL was +0.001949 for MXFP4 and
+0.000101 for FP8. [Complete results CSV](data/chonk-wikitext2-quality-20261208.csv)

Twenty-two variants used the dequantize-on-load BF16 adapter. The dagger in
the figure identifies those variants. These results are descriptive estimates
for a single English corpus under one evaluation protocol. Closely spaced
ranks are descriptive, and the experiment measures the effect of changing
one weight group at a time.
