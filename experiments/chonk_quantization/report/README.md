# CS-433 Project 2 | Chonk 120B quantization report

[Read the current PDF draft](latex/main.pdf) · [Build the paper](latex/README.md) ·
[Section owners and submission checklist](PLAN.md)

Edit the [LaTeX sections](latex/sections/) and [bibliography](references.bib).
The numbered Markdown files are earlier working notes. The PDF still contains
author and Member 2 placeholders. Check the four-page main-text limit again
after all sections are assembled. Ethics, references and appendices have
separate space.

## Trace a result

| Evidence | Where to look |
| --- | --- |
| Checkpoint and 37 exports | [Member 1 handoff](../team/MEMBER1_GROUPED_HANDOFF.md) and [export manifest](../member_1_quantization/reports/grouped-export-20261203.json) |
| Table I and appendix | [Weight groups](latex/sections/methods.tex), [exact sizes](../member_3_performance/model_sizes.md) and [quality loading paths](latex/sections/appendix_artifacts.tex) |
| Figure 1 | Member 2's [WikiText-2 CSV](data/chonk-wikitext2-quality-20261208.csv) and [original heatmap](data/chonk-wikitext2-quality-20261208.png) |
| Table II and Figure 2 | [Joined results](data/grouped-member3-results.json), [all 37 configurations](data/grouped-member3-comparison.md) and [figure and table generator](latex/performance_figure.py) |
| Reproduction and provenance | [Data inventory](data/README.md), [Member 3 verification](../member_3_performance/README.md) and [shared interfaces](../team/INTERFACES.md) |

## Compare like with like

- Use the original `group_id` for labels. For example, `moe_expert_input`
  identifies a weight group and `moe_expert_input-fp4` its MXFP4 variant.
  Join the exact exported model across evaluations using `artifact_id`.
- Quality uses the same 264,526 WikiText-2 validation tokens per artifact.
  Subtract BF16 mean NLL from variant mean NLL. Table II and Figure 2
  display this difference in 10⁻³ nats/token. Figure 1 uses nats/token.
- Initial smoke tests checked loading and generation. WikiText-2 scoring
  used 14 native paths and 22 BF16-on-load adapters among the 36 variants.
  Serving timing used native paths for all 36. The two workloads ran separately.
- Use each candidate's own one-node, four-GPU BF16 control for performance.
  Check the `job_id` in the joined data. The [earlier HF BF16 run](../../../docs/benchmark_2026-11-19.md)
  used four nodes and sixteen GPUs and serves as historical context only.
- Keep logical tensor size, shared disk usage and sampled peak GPU memory
  separate. The [metric definitions](../member_3_performance/README.md#interpret-the-measurements)
  specify units, observation windows and aggregation rules.

Before submission, each owner should review the other sections for consistent
identifiers, loader descriptions and numerical claims. Retain raw logs,
weights and Slurm accounting outside Git. The [submission checklist](PLAN.md#submission-checklist)
covers the remaining team review and the final commit link.
