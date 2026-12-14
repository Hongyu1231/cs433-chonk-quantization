"""Compare like-for-like Chonk quality runs and render the 18 by 2 sensitivity map."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from ..weight_groups import GROUPS
from .grouped import BASELINE, VARIANTS
from .likelihood import aggregate
from .quality_data import read_config, write_json

COMPARABLE_FIELDS = (
    "evaluation_config_sha256", "scope", "weight_bank_sha256", "source_checkpoint", "dataset",
    "tokenizer", "tokenization", "scoring_input_sha256", "scored_tokens", "runtime", "metric_unit",
)


def load_result(path: Path, variant: str) -> dict:
    result = read_config(path)
    if result.get("status") != "completed" or result.get("variant_id") != variant:
        raise ValueError(f"Incomplete or incorrectly labeled result: {path}")
    if result.get("metric_unit") != "natural_log_nll_per_token":
        raise ValueError(f"Unexpected metric units: {path}")
    documents = result["documents"]
    if len(documents) != result["dataset"]["document_count"] or len({row["id"] for row in documents}) != len(documents):
        raise ValueError(f"Missing or duplicate document records: {path}")
    for row in documents:
        if row["scored_tokens"] != max(0, row["tokens"] - 1) or (not row["scored_tokens"] and row["sum_nll"] != 0):
            raise ValueError(f"Invalid document token count or NLL: {path}")
    totals = aggregate((row["sum_nll"], row["scored_tokens"]) for row in documents if row["scored_tokens"])
    if result["scored_tokens"] != totals["scored_tokens"] or any(
        not math.isclose(totals[key], result[key], rel_tol=1e-12, abs_tol=1e-12)
        for key in ("sum_nll", "loss", "perplexity")
    ):
        raise ValueError(f"Reported totals disagree with the window reduction: {path}")
    return result


def collect(root: Path, allow_partial: bool) -> tuple[dict, list[dict], list[str]]:
    baseline = load_result(root / BASELINE / "quality.json", BASELINE)
    rows, missing = [], []
    baseline_docs = [(row["id"], row["scored_tokens"]) for row in baseline["documents"]]
    for variant in VARIANTS:
        group, precision = (None, "bf16") if variant == BASELINE else variant.rsplit("-", 1)
        path = root / variant / "quality.json"
        row = dict(variant_id=variant, group_id=group, precision=precision)
        if not path.exists():
            rows.append({**row, "status": "missing"})
            missing.append(variant)
            continue
        result = baseline if variant == BASELINE else load_result(path, variant)
        fields = [field for field in COMPARABLE_FIELDS if result[field] != baseline[field]]
        if fields or [(doc["id"], doc["scored_tokens"]) for doc in result["documents"]] != baseline_docs:
            raise ValueError(f"Incomparable result {variant}: {', '.join(fields) or 'document token counts'}")
        if (result["group_id"], result["precision"]) != (group, precision):
            raise ValueError(f"Grouped identity inconsistent for {variant}")
        delta = result["loss"] - baseline["loss"]
        rows.append({
            **row, "status": "completed",
            **{key: result[key] for key in (
                "artifact_id", "quantization_format", "loader_mode", "sum_nll", "scored_tokens", "loss", "perplexity",
            )},
            "delta_nll": delta, "delta_ppl": result["perplexity"] - baseline["perplexity"],
            "ppl_change_percent": 100 * math.expm1(delta),
        })
    if missing and not allow_partial:
        raise ValueError(f"Complete the full matrix or use --allow-partial. Missing {len(missing)}: {', '.join(missing)}")
    for precision in ("fp8", "fp4"):
        ranked = sorted(
            (row for row in rows if row["precision"] == precision and row["status"] == "completed"),
            key=lambda row: (-row["delta_nll"], row["group_id"]),
        )
        for rank, row in enumerate(ranked, 1):
            row["sensitivity_rank"] = rank
    return baseline, rows, missing


def plot(path: Path, rows: list[dict], baseline: dict, missing: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import Normalize

    by_id = {item["variant_id"]: item for item in rows}
    deltas = np.array([
        [by_id[f"{group.id}-{precision}"].get("delta_nll", math.nan) for precision in ("fp8", "fp4")]
        for group in GROUPS
    ])
    color_scale = Normalize(vmin=0, vmax=0.01, clip=True)
    cmap = plt.get_cmap("Reds").with_extremes(bad="#e5e7eb")
    fig, ax = plt.subplots(figsize=(7.2, 9.4), layout="constrained")
    image = ax.imshow(deltas, cmap=cmap, norm=color_scale, aspect="auto")
    ax.set_xticks(range(2), ["FP8 E4M3FN", "MXFP4 E2M1"])
    ax.set_yticks(range(len(GROUPS)), [group.id for group in GROUPS])
    ax.xaxis.tick_top()
    for i, group in enumerate(GROUPS):
        for j, precision in enumerate(("fp8", "fp4")):
            point = deltas[i, j]
            mode = by_id[f"{group.id}-{precision}"].get("loader_mode")
            text = "Missing" if math.isnan(point) else f"{point:+.5f}" + (
                " †" if mode == "dequantize_on_load_bf16" else ""
            )
            ax.text(j, i, text, ha="center", va="center", fontsize=9,
                    color="white" if point > 0.0075 else "#111827")
    fig.suptitle("Chonk 120B quality sensitivity", fontsize=15)
    dataset = baseline["dataset"]
    status = "partial " if missing else ""
    ax.set_title(
        f"{dataset['name']} · {dataset['split']} · {status}{baseline['scope']}\n"
        f"BF16 NLL {baseline['loss']:.5f} · {baseline['scored_tokens']:,} scored tokens",
        pad=34, loc="left", fontsize=10,
    )
    ax.set_xlabel("† Dequantized to BF16 at load", loc="left")
    colorbar = fig.colorbar(image, ax=ax, shrink=0.86, pad=0.08)
    ticks = np.linspace(color_scale.vmin, color_scale.vmax, 6)
    colorbar.set_ticks(ticks, labels=[f"{tick:g}" for tick in ticks])
    colorbar.set_label("Δ NLL vs BF16 (nats/token)")
    fig.savefig(path / "sensitivity.png", dpi=200)
    fig.savefig(path / "sensitivity.svg")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    baseline, rows, missing = collect(args.results, args.allow_partial)
    args.output.mkdir(parents=True, exist_ok=False)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (args.output / "sensitivity.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    write_json(args.output / "sensitivity.json", {
        "schema_version": 1, "scope": baseline["scope"], "complete": not missing,
        "quality_config_id": baseline["quality_config_id"], "dataset": baseline["dataset"],
        "evaluation_config_sha256": baseline["evaluation_config_sha256"], "missing": missing, "variants": rows,
    })
    if not args.no_plot:
        plot(args.output, rows, baseline, missing)
    print(args.output)


if __name__ == "__main__":
    main()
