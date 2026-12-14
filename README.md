# Which Weights Can Go Low-Precision? Group-wise FP8 and MXFP4 Sensitivity of a 120B Hybrid MoE Language Model

EPFL CS-433 Machine Learning, Project 2 (ML4Science), hosted by the Machine
Learning and Optimization Laboratory (MLO, Prof. Martin Jaggi) as part of the
Swiss AI Initiative.

Authors: Hongyu Chen, Chih-Ching Fan, Yiyang Chen.

- **Report:** [`experiments/chonk_quantization/report/latex/main.pdf`](experiments/chonk_quantization/report/latex/main.pdf)
- **Code organization, setup, reproduction steps and data location:**
  [`experiments/chonk_quantization/README.md`](experiments/chonk_quantization/README.md)

## Interactive Figure 2

1. Open [figure2.html](experiments/chonk_quantization/report/latex/figure2.html) on GitHub and click **Download raw file** (the down-arrow icon).
2. Open the downloaded `figure2.html` in a browser. It works offline, with no installation or server.
3. Hover over a point to see its weight group. Click to pin the FP8 and MXFP4 comparison, or select a group from the menu. If points overlap, click the cluster and choose from the list below the charts. Use **Reset** to restore all 36 variants.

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
