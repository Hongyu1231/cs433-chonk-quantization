# Which Weights Can Go Low-Precision? Group-wise FP8 and MXFP4 Sensitivity of a 120B Hybrid MoE Language Model

EPFL CS-433 Machine Learning, Project 2 (ML4Science), hosted by the Machine
Learning and Optimization Laboratory (MLO, Prof. Martin Jaggi) as part of the
Swiss AI Initiative.

Authors: Hongyu Chen, Chih-Ching Fan, Yiyang Chen.

- **Report:** [`experiments/chonk_quantization/report/latex/main.pdf`](experiments/chonk_quantization/report/latex/main.pdf)
- **Code organization, setup, reproduction steps and data location:**
  [`experiments/chonk_quantization/README.md`](experiments/chonk_quantization/README.md)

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
