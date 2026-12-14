# 1. Introduction — primary editor Member 2

## 1.1 Motivation

[TODO: Explain why Chonk 120B MoE inference cost, model quality, memory, and
storage matter. Introduce weight-only precision as the project variable. Avoid
claiming that fewer bits automatically improve speed or quality.]

## 1.2 Research questions

State questions that the experiments can actually answer:

1. [TODO: Does the selected INT8 method preserve quality relative to the matched
   BF16 control?]
2. [TODO: Does the selected INT4 method preserve quality relative to the matched
   BF16 control?]
3. [TODO: How do throughput, latency, GPU memory, loading time, and logical weight
   storage change under the same serving workload?]
4. [TODO: Which conclusions remain unavailable because native precision,
   checkpoint identity, loader support, or calibration is unverified?]

## 1.3 Contributions and scope

Use a short numbered list, with one evidence source per contribution:

- [TODO: Member 1's validated artifact/manifest and quantization correctness work.]
- [TODO: Member 2's reproducible quality protocol and semantic metric checks.]
- [TODO: Member 3's Clariden execution, matched performance protocol, and provenance.]
- [TODO: Shared comparison analysis, if all variants pass the gates.]

The completed repository run is an HF BF16 control; it is not evidence for the
native BF16/FP8 baseline or for INT8/INT4 support. Link to the [run report](../../../docs/benchmark_2026-11-19.md)
and state this boundary in the scope paragraph.

## 1.4 Related work

[TODO: Position the selected weight-only quantization methods and MoE-specific
constraints. Member 1 supplies method references; Member 2 edits the paragraph and maintains
references.bib. Cite actual papers, model/data sources, and pinned framework code;
distinguish a documented generic format from support verified for Chonk.]
