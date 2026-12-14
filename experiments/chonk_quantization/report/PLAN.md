# Report plan (CS-433 Project 2)

**Deadline: Thursday 2026-12-17, 16:00 sharp**, on <http://mlcourse.epfl.ch>.
Submit a PDF (4 pages + extra pages for ethics, references and appendices) and a
GitHub link of the form `https://github.com/<user>/<repo>/tree/<final-commit-hash>`.

Working title: *Which Weights Can Go Low-Precision? Group-wise FP8 and MXFP4
Sensitivity of a 120B Hybrid MoE Language Model*

## Where to write

Write in LaTeX under [`latex/sections/`](latex/sections/). The Markdown files in the table
record the starting drafts. Review the [compiled draft](latex/main.pdf) against the [evidence index](README.md). Build instructions are in
[`latex/README.md`](latex/README.md).

| File | Owner | Pages | Start from | Status |
| --- | --- | ---: | --- | --- |
| `abstract.tex` | Member 3 | - | `00_abstract.md` | draft complete, revisit after team review |
| `introduction.tex` | Member 2 | 0.4 | `01_introduction.md` (template only) | to write |
| `methods.tex` | Member 1 | 0.8 | - | **written, please review** |
| `setup.tex` | Member 3 | 0.4 | `03_experimental_setup.md` | draft complete, paired controls and metrics documented |
| `results_quality.tex` | Member 2 | 0.8 | `04_quality_results.md` | original heatmap included, text and Figure 1 caption pending |
| `results_performance.tex` | Member 3 | 0.8 | `05_performance_results.md` | draft complete, Table II and Figure 2 regenerated |
| `discussion.tex` | Member 2 | 0.5 | `06_discussion_conclusion.md` (template only) | to write |
| `ethics.tex` (extra page) | Member 1 | - | - | **written, please review** |
| `appendix_artifacts.tex` | Member 1 | - | - | **written** |
| `appendix_ai_usage.tex` | Member 1 assembles | - | - | Members 1 and 3 drafted, Member 2 pending |
| `../references.bib` | everyone | - | - | add only what you cite |
| `main.tex` (title, authors, lab) | Member 1 | - | - | Member 2 name and email pending |

Member 3 maintains [Table II and Figure 2](latex/README.md#regenerate-table-ii-and-figure-2) and the [benchmark guide](../member_3_performance/README.md).

Member 1 also owns the repository side: README submission section, reproduction
commands, data-availability note, and the GitHub access question with the lab.

## Story the report must tell

1. **Problem:** serving Chonk needs a lower-precision weight format, but it is unknown
   which of its weight groups tolerate FP8 or MXFP4.
2. **Method:** 37 matched artifacts, one group changed at a time, RTN, weight-only.
3. **Baseline:** the BF16 control in the same layout; same-job BF16 for performance.
4. **Results:** per-group ΔNLL (Fig. 1); size, memory and throughput trade-off (Fig. 2, Table II).
5. **Answer:** which groups can go low-precision, and what it buys.
6. **Limits:** English only, RTN only, single-group, one serving workload.

## Consistency rules

- Quality numbers come only from Member 2's WikiText-2 run
  (`data/chonk-wikitext2-quality-20261208.*`). The 199-token smoke test is a loading
  check, never a quality result.
- Say "dequantize-on-load adapter" for how 22 variants were *scored*, and "native
  loader" for how all 36 were *benchmarked*. The other 14 variants used native loading for scoring.
- Use the original `group_id` values in tables and plot labels, e.g. `moe_expert_input` and `kda_convolution`.
- No INT8/INT4 results in the main text; those were an earlier phase.

## Timeline

| Date | Done by end of day |
| --- | --- |
| Sun 12-13 | Skeleton and Methods pushed (Member 1). Message to the lab about repo access. |
| Mon 12-14 | Every section has a full first draft in LaTeX. |
| Tue 12-15 | Compiles; cut to 4 pages; captions; AI-usage paragraphs; README done. |
| Wed 12-16 | All three check every number against `data/`. Outside proofreader. Run the README commands on a clean clone. |
| Thu 12-17, by 12:00 | Freeze the final commit, export PDF, submit. Buffer until 16:00. |

## Submission checklist

- [ ] No red `\todo` left; PDF main text ≤ 4 pages
- [ ] Meaningful title on the PDF and in the form; all names and EPFL emails
- [ ] Ethics section 200-400 words
- [ ] AI-usage appendix with a paragraph from each member
- [ ] Every figure has axis labels, units and a caption saying what to learn
- [ ] README explains code layout, setup with versions, how to reproduce, where the data is
- [ ] Graders can open the GitHub link (repo access settled with the lab)
- [ ] Link points to the final commit hash
