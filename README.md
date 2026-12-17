# Which Weights Can Go Low-Precision? Group-wise FP8 and MXFP4 Sensitivity of a 120B Hybrid MoE Language Model

EPFL CS-433 Machine Learning, Project 2 (ML4Science), hosted by the Machine
Learning and Optimization Laboratory (MLO, Prof. Martin Jaggi) as part of the
Swiss AI Initiative.

Authors: Hongyu Chen, Chih-Ching Fan, Yiyang Chen.

- **Report:** [`experiments/chonk_quantization/report/latex/main.pdf`](experiments/chonk_quantization/report/latex/main.pdf)
- **Code organization, setup, reproduction steps and data location:**
  [`experiments/chonk_quantization/README.md`](experiments/chonk_quantization/README.md)

## Reproduce the results

With Python 3.11, follow the [CPU setup and tests](experiments/chonk_quantization/README.md#setup)
to regenerate the weight-size table, Table II and Figure 2 from the published data.
Rerunning model inference requires access to the lab checkpoint and Clariden.

## Interactive Figure 2

**[Explore Figure 2 online](https://hongyu1231.github.io/cs433-chonk-quantization/experiments/chonk_quantization/report/latex/figure2.html)** · 18 weight groups, 36 variants. No installation required.

Hover over a point to see its weight group. Click to pin the FP8 and MXFP4 comparison, or select a group from the menu. If points overlap, click the cluster and choose from the list below the charts. Use **Reset** to restore all 36 variants.

**Offline option.** Open the [standalone HTML for this report](https://github.com/Hongyu1231/cs433-chonk-quantization/blob/d13e103e0a33ed1037392a592b691315261a1a23/experiments/chonk_quantization/report/latex/figure2.html) on GitHub, select **Download raw file** and open the saved file in your browser. It contains all data and scripts. If you cloned the repository, open `experiments/chonk_quantization/report/latex/figure2.html` directly.

The [report PDF](experiments/chonk_quantization/report/latex/main.pdf) includes the static plots. See the [reproduction steps](experiments/chonk_quantization/report/latex/README.md#regenerate-table-ii-and-figure-2) to regenerate both versions.

## Repository layout

| Path | Contents |
| --- | --- |
| `experiments/chonk_quantization/` | Our project: quantization, evaluation, benchmarking, results and report |
| `tests/` | Unit tests for our code |
| `docs/` | Clariden cluster setup and the first BF16 benchmark run |
| `inference/`, `evals/`, `scripts/clariden/` | Parts of the lab's shared Apertus 2 code that our scripts call |
| `pyproject.toml`, `uv.lock` | Pinned cluster environment |

## Acknowledgement

`inference/`, `evals/` and `scripts/clariden/` come from the Swiss AI
`apertus2_experiments` repository and are published here with the lab's
permission. The Chonk model weights are not public; see the project README for
how they were obtained and where our 37 quantized artifacts are stored.
