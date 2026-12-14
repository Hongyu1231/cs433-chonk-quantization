"""Summarize smoke_grouped.sbatch outputs against the baseline-bf16 run (stdlib only)."""

import argparse
import json
from pathlib import Path


def pooled(likelihood: dict) -> tuple[float, int]:
    tokens = sum(v["tokens"] for v in likelihood.values())
    return sum(v["sum_nll"] for v in likelihood.values()) / tokens, tokens


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_dirs", nargs="+", type=Path, help="in submission order; a later run of a variant wins")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = {}
    for job_dir in args.job_dirs:
        for variant_dir in sorted(p for p in job_dir.iterdir() if p.is_dir()):
            status = (variant_dir / "status").read_text().strip() if (variant_dir / "status").exists() else "unknown"
            smoke = variant_dir / "smoke.json"
            attempts = runs.get(variant_dir.name, {}).get("attempts", []) + [f"{job_dir.name}:{status}"]
            model_dir = variant_dir / "model_dir"
            adapter = model_dir.exists() and "runtime-views" in model_dir.read_text()
            runs[variant_dir.name] = {"job": job_dir.name, "status": status, "attempts": attempts,
                                      "runtime_path": "dequantize_on_load_bf16" if adapter else "native",
                                      "smoke": json.loads(smoke.read_text()) if smoke.exists() else None,
                                      "shim_active": "member1-shim" in (variant_dir / "server.log").read_text(errors="replace")}
    base = runs["baseline-bf16"]["smoke"]
    base_nll, _ = pooled(base["likelihood"])
    rows = []
    for name, run in sorted(runs.items()):
        row = {"variant_id": name, "job": run["job"], "status": run["status"],
               "runtime_path": run["runtime_path"], "attempts": run["attempts"]}
        smoke = run["smoke"]
        if smoke and run["status"] == "passed":
            nll, tokens = pooled(smoke["likelihood"])
            row.update({
                "seconds_to_healthy": round(smoke["seconds_to_healthy"]),
                "pooled_mean_nll": round(nll, 4), "delta_vs_baseline": round(nll - base_nll, 4),
                "scored_tokens": tokens,
                "token_ids_identical": all(smoke["likelihood"][k]["token_ids"] == base["likelihood"][k]["token_ids"]
                                           for k in base["likelihood"]),
                "greedy_identical_to_baseline": sum(a["text"] == b["text"] for a, b in
                                                    zip(smoke["generations"], base["generations"], strict=True)),
                "greedy_prompts": len(base["generations"]),
                "fp8_shim_needed": name.endswith("-fp8") and run["runtime_path"] == "native",
                "generations": [g["text"] for g in smoke["generations"]],
            })
        rows.append(row)
    args.out.write_text(json.dumps({"baseline_pooled_mean_nll": round(base_nll, 4), "variants": rows}, indent=1) + "\n")
    for row in rows:
        print(row["variant_id"], row["status"], row["runtime_path"], len(row["attempts"]), row.get("seconds_to_healthy"), row.get("pooled_mean_nll"),
              row.get("delta_vs_baseline"), f'{row.get("greedy_identical_to_baseline")}/{row.get("greedy_prompts")}',
              row.get("token_ids_identical"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
