"""Render the grouped weight-size table from Member 1's checked-in evidence."""

import json
from collections import Counter
from pathlib import Path

REPORTS = Path(__file__).resolve().parent.parent / "member_1_quantization" / "reports"
EXPORT = REPORTS / "grouped-export-20261203.json"
SMOKE = REPORTS / "grouped-smoke-20261204.json"
SOURCE = REPORTS / "grouped-source-inspection-20261203.json"


def main() -> None:
    export = json.loads(EXPORT.read_bytes())
    variants = export["variants"]
    by_variant = {row["variant_id"]: row for row in variants}
    smoke = json.loads(SMOKE.read_bytes())["variants"]
    runtime = {row["variant_id"]: row for row in smoke}
    groups = Counter((row["group_id"], row["precision"]) for row in variants)
    if (
        len(variants) != 37
        or len(by_variant) != 37
        or len({row["artifact_id"] for row in variants}) != 37
        or len(smoke) != 37
        or by_variant.keys() != runtime.keys()
        or groups.pop((None, "bf16"), 0) != 1
        or len({group for group, _ in groups}) != 18
        or set(groups.values()) != {1}
        or {precision for _, precision in groups} != {"fp8", "fp4"}
        or any(row["static_validation"] != "passed" for row in variants)
        or any(row["status"] != "passed" for row in smoke)
        or Counter(row["runtime_path"] for row in smoke)
        != {"native": 15, "dequantize_on_load_bf16": 22}
    ):
        raise ValueError(
            "export and smoke evidence does not match the 37-variant sweep"
        )
    baseline = by_variant["baseline-bf16"]["representation_bytes"]
    source = json.loads(SOURCE.read_bytes())
    if baseline != source["source_tensor_bytes"]:
        raise ValueError("BF16 representation differs from source tensor bytes")
    expected_groups = {
        (group, precision) for group in source["groups"] for precision in ("fp8", "fp4")
    }
    if groups.keys() != expected_groups:
        raise ValueError("export groups differ from source inspection")
    for row in variants:
        if row["group_id"] is not None:
            group = source["groups"][row["group_id"]]
            expected = (
                baseline - group["source_bytes"] + group[f"{row['precision']}_bytes"]
            )
            if row["representation_bytes"] != expected:
                raise ValueError(
                    f"size differs from source inspection: {row['variant_id']}"
                )

    print("# Grouped Chonk weight sizes")
    print()
    print(
        f"Source: Member 1 grouped export job `{export['job']}`, "
        f"producer commit `{export['producer_git_commit']}`. "
        "Smoke paths and job IDs come from the December 4 smoke summary."
    )
    print()
    print(
        "Logical weight size is the sum of serialized tensor payload bytes, including"
    )
    print(
        "quantization scales. Each artifact uses the same definition as baseline-bf16."
    )
    print("Shard headers, index and tokenizer bytes are excluded. GB uses 10^9 bytes.")
    print("Saved bytes are baseline bytes minus variant bytes. Percent uses BF16 as")
    print("the denominator and is rounded to six decimal places.")
    print()
    print(
        "| Variant | Artifact ID | Format | Logical bytes | Logical GB | Saved bytes | Saved % | Smoke path | Smoke job |"
    )
    print("| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |")
    for row in variants:
        variant = row["variant_id"]
        size = row["representation_bytes"]
        if type(size) is not int or not 0 < size <= baseline:
            raise ValueError(f"invalid logical weight size for {variant}")
        saved = baseline - size
        run = runtime[variant]
        print(
            f"| `{variant}` | `{row['artifact_id']}` | {row['format']} | "
            f"{size} | {size / 10**9:.9f} | {saved} | {100 * saved / baseline:.6f} | "
            f"{run['runtime_path']} | {run['job']} |"
        )


if __name__ == "__main__":
    main()
