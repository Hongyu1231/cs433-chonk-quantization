# 6. Discussion and conclusion — primary editor Member 2

## 6.1 Findings

Answer the research questions in the same order as the introduction. Separate
verified observations from interpretation:

- Observation: [TODO: quote a canonical quality/performance result and source.]
- Interpretation: [TODO: explain the likely effect, with matching-control caveat.]
- Non-result: [TODO: state which variant or metric was not measured and why.]

## 6.2 Limitations and threats to validity

Address the items that apply, with a provenance link rather than vague language:

- the native mixed BF16/FP8 checkpoint precision and target 1T-token counter;
- custom Chonk MoE loader/kernel support for INT8/INT4;
- calibration dataset size and sparse-expert coverage;
- synthetic versus task-realistic performance workloads;
- sampled GPU memory and KV-cache inclusion;
- fixed-load versus saturation behavior;
- different backends or parallel layouts;
- number of quality examples and repetitions;
- preemptable-partition interruptions or failed/OOM attempts.

The current verified HF BF16 run is a control and does not by itself answer the
quantization quality question. Keep that sentence unless later evidence changes
it.

## 6.3 Conclusion

Write three short paragraphs: (1) what was established, (2) what remains
unresolved, and (3) the next gated experiment. Do not claim INT8/INT4 success until
the artifact, loader, quality, and performance records all pass review.

## 6.4 Contributions statement

Replace the placeholders after the team agrees:

> Member 1 implemented and validated the quantization artifacts and metadata. Member 2 defined
> and ran the quality evaluation and analysis. Member 3 implemented the Clariden serving
> and performance workflow and collected the infrastructure measurements. All
> authors reviewed the experimental protocol, results, limitations, and final
> report.
