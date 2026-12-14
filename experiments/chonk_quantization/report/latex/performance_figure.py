"""Run with Python 3 and matplotlib to rebuild Fig. 2, its offline explorer and the table rows."""
import json
from math import isclose
from pathlib import Path
from statistics import median, stdev

import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
data = json.loads((here.parent / "data/grouped-member3-results.json").read_bytes())
base, *rows = data["variants"]
controls = {r["job_id"]: r for r in base["performance"]}
assert len(controls) == 19 and len({r["artifact_id"] for r in rows}) == 36

groups = {
    "moe_expert_input", "moe_expert_output", "moe_shared_output",
    "attention_qkv", "kda_convolution", "moe_router",
}


def rate(record):
    samples = [r["output_tokens_per_second"] for r in record["repetitions"]]
    assert len(samples) == 3 and record["archive_status"] == "verified"
    return median(samples)


records = []
positions = {}
table = []
points = {"fp8": [], "fp4": []}
for row in rows:
    group, fmt = row["variant_id"].rsplit("-", 1)
    run, = row["performance"]
    ref = controls[run["job_id"]]
    assert ref["container_image_digest"] == run["container_image_digest"]
    speed = 100 * (rate(run) / rate(ref) - 1)
    saved = 100 * (1 - run["peak_gpu_memory_gb"] / ref["peak_gpu_memory_gb"])
    loss = 1000 * (row["mean_nll"] - base["mean_nll"])
    assert isclose(speed, run["output_change_pct"], abs_tol=1e-7)
    assert isclose(saved, run["peak_gpu_memory_saved_pct"], abs_tol=1e-7)
    assert isclose(loss, 1000 * row["delta_nll"], abs_tol=1e-7)
    positions[row['variant_id']] = (loss, speed, saved)
    records.append(dict(group=group, fmt="FP8" if fmt == "fp8" else "MXFP4",
                        loss=loss, speed=speed, saved=saved, job=run["job_id"],
                        rate=rate(run), control=rate(ref), peak=run["peak_gpu_memory_gb"],
                        refPeak=ref["peak_gpu_memory_gb"], size=row["logical_weight_bytes"]/1e9))
    points[fmt].append((loss, speed, saved))
    if group in groups:
        name = r"\variant{" + group.replace("_", r"\_") + "}" if fmt == "fp8" else ""
        label = "FP8" if fmt == "fp8" else "MXFP4"
        gb = row["logical_weight_bytes"] / 1e9
        table.append(f"{name} & {label} & {gb:.3f} & {loss:.3f} & ${speed:+.2f}$ & {saved:.2f} " + r"\\")
    if row["variant_id"] == "moe_shared_output-fp4":
        for rec in (ref, run):
            print("Median, sample SD", rate(rec), stdev(r["output_tokens_per_second"] for r in rec["repetitions"]))
assert len(table) == 12 and all(len(p) == 18 for p in points.values())
(here / "sections/performance_rows.tex").write_text("\\newcommand{\\servingrows}{%\n" + "\n".join(table) + "\n}\n", encoding="ascii")

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": .6})
fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.35), sharex=True,
                         gridspec_kw={"height_ratios": [1.25, 1]})
fig.subplots_adjust(left=.18, right=.96, bottom=.152, top=.9, hspace=.48)
for ax, metric, label, ticks in zip(axes, (1, 2),
        ("Throughput change (%)", "Peak GPU memory\nsavings (%)"),
        ([-60, -30, 0, 30], [0, 1, 2])):
    ax.set_xscale("symlog", linthresh=.1, linscale=.45)
    ax.set_xlim(-.11, 13)
    ax.set_yticks(ticks)
    ax.set_ylabel(label, fontsize=7.6, color="#152e46", labelpad=4)
    ax.set_xlabel("ΔNLL (10⁻³ nats/token)", fontsize=7.6, labelpad=2)
    ax.tick_params(axis="x", labelbottom=True)
    ax.tick_params(labelsize=7, length=2, pad=2)
    ax.grid(axis="y", color=".9", lw=.5)
    ax.axvline(0, color=".45", ls=":", lw=.7)
    ax.axhline(0, color=".4", lw=.65)
    for fmt, title, marker, color in [("fp8","FP8","o","#006697"),("fp4","MXFP4","^","#bd460d")]:
        pts = points[fmt]
        ax.scatter([p[0] for p in pts], [p[metric] for p in pts], s=17, marker=marker,
                   color=color, label=title, edgecolor="white", linewidth=.35, zorder=3)
axes[0].set_ylim(-75, 70)
axes[1].set_ylim(-.18, 2.15)
axes[1].set_xticks([-.1,0,.1,.3,1,3,10], ["−0.1","0","0.1","0.3","1","3","10"])
fig.align_ylabels(axes)
axes[0].legend(loc="lower center", bbox_to_anchor=(.5,1.02), ncol=2, frameon=False,
               fontsize=7, handletextpad=.1, columnspacing=.5, borderpad=0)


def callout(panel, variant, x, y):
    group, fmt = variant.rsplit("-", 1)
    point = positions[variant]
    color = "#005983" if fmt == "fp8" else "#a13d0b"
    axes[panel].annotate(group, (point[0], point[panel+1]),
                         xytext=(x, y), textcoords="axes fraction",
                         fontsize=6.5, ha="center", va="center", color=color,
                         bbox=dict(facecolor="white", edgecolor="none", pad=.6),
                         arrowprops=dict(arrowstyle="-", color=color, lw=.65,
                                         shrinkA=1, shrinkB=3))


callout(0, "kda_convolution-fp8", .31, .90)
callout(0, "moe_shared_output-fp4", .78, .93)
callout(0, "moe_expert_input-fp8", .23, .12)
callout(1, "kda_output-fp8", .16, .60)
callout(1, "attention_qkv-fp8", .47, .49)
callout(1, "kda_convolution-fp4", .80, .59)
fig.savefig(here / "performance.pdf", metadata={"CreationDate": None})

template = (here / "explorer.template.html").read_text(encoding="utf-8")
payload = json.dumps(records, separators=(",", ":")).replace("<", r"\u003c")
(here / "figure2.html").write_text(template.replace("/*DATA*/[]", payload), encoding="utf-8")
