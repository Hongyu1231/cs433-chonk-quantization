# LaTeX report source

This directory is the **source of truth** for the submitted PDF. The Markdown
files one level up are working notes. The [compiled report](main.pdf) is included here. All figure and table inputs are checked in, so compiling it requires
only a LaTeX toolchain. Run local commands below from this directory unless
a command explicitly starts at the repository root.

## Build the paper

**Overleaf (easiest).** Upload the whole `report/` directory, keeping its layout
(`latex/` next to `data/` and `references.bib`). Set the main document to
`latex/main.tex` and the compiler to pdfLaTeX.

**Tectonic (single executable, no TeX install).** Download `tectonic.exe` from
<https://github.com/tectonic-typesetting/tectonic/releases> (tested with 0.17.0) and
run `tectonic -X compile main.tex` in this directory. It downloads IEEEtran and the
other packages on first use and runs BibTeX itself.

**Local TeX Live / MiKTeX.** From the repository root, run

```bash
cd experiments/chonk_quantization/report/latex
latexmk -pdf main.tex      # or: pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Figure 1 uses [Member 2’s original PNG](../data/chonk-wikitext2-quality-20261208.png).
Figure 2 uses [performance.pdf](performance.pdf). Table II includes
[performance_rows.tex](sections/performance_rows.tex). BibTeX reads
[references.bib](../references.bib).

## Regenerate Table II and Figure 2

This optional step uses only the [published results](../data/grouped-member3-results.json).
It overwrites `performance.pdf`, `sections/performance_rows.tex` and
[figure2.html](figure2.html). Keep [explorer.template.html](explorer.template.html)
next to the script. The HTML embeds all 36 measurements and works offline.
[Explore Figure 2 online](https://hongyu1231.github.io/cs433-chonk-quantization/experiments/chonk_quantization/report/latex/figure2.html). For offline use, select **Download raw file** on [GitHub](https://github.com/Hongyu1231/cs433-chonk-quantization/blob/d13e103e0a33ed1037392a592b691315261a1a23/experiments/chonk_quantization/report/latex/figure2.html) and open the saved file in a browser. Select
a group to highlight both formats, or click a cluster and choose a nearby
point from the list below the charts. No server or extra package is needed.

Run from
`experiments/chonk_quantization/report/latex/` in a Python environment with
Matplotlib. Tested with Python 3.11.3, Matplotlib 3.10.7 and Tectonic 0.17.0.

```bash
python -m pip install matplotlib==3.10.7
python performance_figure.py
tectonic -X compile main.tex
```

The [generator](performance_figure.py) checks 19 BF16 controls and 36
quantized variants. It recomputes median throughput, peak memory savings
and signed loss changes against the stored values. Run with Python assertions
enabled. The two printed lines give median throughput and sample standard
deviation for BF16, then `moe_shared_output-fp4`, in tokens/s.

Check the outputs before committing.

- Table II contains 12 rows for six groups in FP8 and MXFP4. The first row
  of each pair gives the original `group_id`.
- Figure 2 plots all 36 variants in both panels. The horizontal axis shows
  ΔNLL in 10⁻³ nats/token. The vertical axes report percentages relative
  to the BF16 run from the same Slurm job.
- Review `main.pdf` for clipped labels, unresolved citations and outstanding
  red placeholders. If only the TeX source changed, skip the Python step.
  Tectonic may need network access to populate its package cache.

For the original size inventory, archive verification and instructions
for rerunning the benchmark, see the [Member 3 guide](../../member_3_performance/README.md).

## Rules

- One file per section, one owner per file (see [../PLAN.md](../PLAN.md)). Edit only
  your own files to avoid merge conflicts; ask the owner for anything else.
- `\todo{...}` prints in red. The submitted PDF must contain none.
- Every number must come from a committed file in `../data/` or a Member's report.
- Sections 1-5 must fit in **4 pages**. Ethics, references and appendices are extra pages.
