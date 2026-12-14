"""Plot measured serving improvements against matched WikiText-2 loss changes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from .pilot import BASELINE

FORMATS = {
    "fp8_e4m3fn": ("FP8", "#0072B2"),
    "mxfp4_e2m1": ("MXFP4", "#D55E00"),
}
LABELS = {
    "attention_gate": "Attn gate",
    "attention_output": "Attn output",
    "attention_qkv": "Attn QKV",
    "moe_latent_down": "MoE latent down",
    "moe_latent_up": "MoE latent up",
    "moe_shared_input": "MoE shared input",
    "moe_shared_output": "MoE shared output",
    "kda_beta": "KDA beta",
    "kda_convolution": "KDA convolution",
    "kda_decay_input": "KDA decay input",
    "kda_decay_output": "KDA decay output",
    "kda_gate_input": "KDA gate input",
    "kda_gate_output": "KDA gate output",
    "kda_output": "KDA output",
    "kda_qkv": "KDA QKV",
    "moe_router": "MoE router",
    "moe_expert_input": "MoE expert input",
    "moe_expert_output": "MoE expert output",
}
MARKERS = (
    "o",
    "s",
    "^",
    "D",
    "P",
    "v",
    "X",
    "h",
    "<",
    ">",
    "p",
    "H",
    "*",
    "d",
    "8",
    (4, 1, 45),
    (5, 1, 36),
    (6, 0, 30),
)


def performance_points(data):
    variants = data["variants"]
    baseline = next(row for row in variants if row["variant_id"] == BASELINE)
    controls = {
        run["job_id"]: run
        for run in baseline["performance"]
        if run["archive_status"] == "verified" and run["runtime_path"] == "native"
    }
    points = []
    for row in variants:
        if row["format"] not in FORMATS:
            continue
        runs = [
            run
            for run in row["performance"]
            if run["archive_status"] == "verified" and run["runtime_path"] == "native"
        ]
        if not runs:
            continue
        throughput = []
        memory = []
        for run in runs:
            control = controls[run["job_id"]]
            throughput.append(
                100
                * (
                    run["output_tokens_per_second"]
                    / control["output_tokens_per_second"]
                    - 1
                )
            )
            memory.append(
                100 * (1 - run["peak_gpu_memory_gb"] / control["peak_gpu_memory_gb"])
            )
        group = row["variant_id"].rsplit("-", 1)[0]
        points.append(
            {
                "group": group,
                "label": LABELS.get(group, group.replace("_", " ")),
                "format": row["format"],
                "quality_loader_path": row["quality_loader_path"],
                "delta_nll": row["delta_nll"],
                "throughput": median(throughput),
                "memory": median(memory),
            }
        )
    return points


def plot(points, output_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    groups = sorted({point["group"] for point in points})
    group_markers = dict(zip(groups, MARKERS, strict=False))
    if len(group_markers) != len(groups):
        raise ValueError("add group markers before plotting additional weight groups")
    group_labels = {point["group"]: point["label"] for point in points}
    format_handles = [
        Line2D([], [], marker="o", color=color, linestyle="none", label=label)
        for fmt, (label, color) in FORMATS.items()
        if any(point["format"] == fmt for point in points)
    ]
    group_handles = [
        Line2D(
            [],
            [],
            marker=group_markers[group],
            linestyle="none",
            color="#495562",
            label=group_labels[group],
        )
        for group in groups
    ]

    for field, ylabel, title in (
        (
            "throughput",
            "Generated-token throughput change (%)",
            "Throughput improvement vs loss degradation",
        ),
        (
            "memory",
            "Sampled peak GPU memory savings (%)",
            "GPU memory savings vs loss degradation",
        ),
    ):
        fig, ax = plt.subplots(figsize=(8.8, max(5.4, 2 + len(groups) * 0.22)))
        fig.subplots_adjust(left=0.10, right=0.74, bottom=0.20, top=0.90)
        ax.set_axisbelow(True)
        ax.grid(alpha=0.23, color="#93A0AB")
        ax.axhline(0, color="#697681", linewidth=1)
        ax.axvline(0, color="#697681", linewidth=1)
        for point in points:
            _, color = FORMATS[point["format"]]
            ax.scatter(
                point["delta_nll"],
                point[field],
                s=92,
                color=color,
                marker=group_markers[point["group"]],
                linewidths=0.6,
                edgecolors="white",
                zorder=3,
            )
        ax.margins(x=0.10, y=0.15)
        ax.set_xlabel("Change in mean WikiText-2 NLL vs BF16 (nats/token)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        fig.legend(
            handles=format_handles,
            title="Precision",
            loc="upper left",
            bbox_to_anchor=(0.755, 0.91),
            frameon=False,
        )
        fig.legend(
            handles=group_handles,
            title="Weight group",
            loc="upper left",
            bbox_to_anchor=(0.755, 0.74),
            fontsize=8.5,
            frameon=False,
        )
        if field == "memory" and len(points) >= 12:
            zoom = ax.inset_axes([0.36, 0.29, 0.55, 0.35])
            zoom.set_title("Near-zero loss change", loc="left", fontsize=8)
            zoom.grid(alpha=0.23, color="#93A0AB")
            zoom.set_xlim(-0.00010, 0.00021)
            zoom.set_ylim(1.70, 1.84)
            zoom.set_xticks([-0.0001, 0, 0.0001, 0.0002])
            zoom.tick_params(labelsize=7)
            for point in points:
                _, color = FORMATS[point["format"]]
                zoom.scatter(
                    point["delta_nll"],
                    point[field],
                    color=color,
                    marker=group_markers[point["group"]],
                    s=30,
                    edgecolors="white",
                    linewidths=0.4,
                    zorder=3,
                )
        fig.text(
            0.10,
            0.07,
            f"{len(points)} verified native configurations, each compared with same-job BF16.",
            fontsize=8,
            color="#45515B",
        )
        if any(point["quality_loader_path"] != "native" for point in points):
            fig.text(
                0.10,
                0.035,
                "Loss for adapter-evaluated variants comes from the BF16-on-load quality run.",
                fontsize=8,
                color="#45515B",
            )
        fig.savefig(output_dir / f"{field}-vs-loss.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="joined Member 3 JSON results")
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    points = performance_points(json.loads(args.input.read_bytes()))
    if not points:
        parser.error("no verified native comparisons with matched BF16 controls")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot(points, args.output_dir)


if __name__ == "__main__":
    main()
