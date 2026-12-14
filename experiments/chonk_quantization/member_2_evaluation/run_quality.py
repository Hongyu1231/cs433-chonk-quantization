"""Score a frozen Chonk corpus with the vLLM token-ID completions API."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
from urllib.request import urlopen

from ..member_1_quantization.smoke_client import _post
from .grouped import INDEX, identity, verify_artifact
from .likelihood import aggregate, rolling_windows, score_response
from .quality_data import load_frozen, read_config, sha256, write_json

PROBE = "Causal likelihood probe: Zürich, 中文 and repeated tokens. Repeated tokens."


def run_quality(
    artifact_manifest: Path, loader_profile: Path, evaluation_config: Path, output_dir: Path,
) -> Path:
    """Evaluate a verified, already running endpoint. Return the completed result path."""
    from tokenizers import Tokenizer

    config, documents = load_frozen(evaluation_config)
    profile = read_config(loader_profile)
    artifact = verify_artifact(artifact_manifest, profile["variant_id"])
    weights = artifact_manifest.parent / "weights"
    tokenizer_path = weights / "tokenizer.json"
    if (
        artifact["artifact_id"] != profile["artifact_id"]
        or artifact["source_checkpoint"]["revision"] != config["tokenizer"]["revision"]
        or artifact["tokenizer"]["sha256"] != config["tokenizer"]["sha256"]
        or profile["backend"] != config["likelihood"]["backend"]
        or profile["server_context_length"] != config["tokenization"]["server_context_length"]
    ):
        raise ValueError("Loader profile, artifact, and evaluation protocol disagree")
    model_dir = Path(profile["model_dir"])
    if any(sha256(model_dir / name) != sha256(weights / name) for name in (INDEX, "tokenizer.json")):
        raise ValueError("Served directory index or tokenizer differs from the grouped artifact")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    url, model = profile["endpoint"].rstrip("/"), profile["model"]
    with urlopen(f"{url}/v1/models", timeout=30) as reply:
        entries = json.load(reply)["data"]
    if not any(row["id"] == model and Path(row["root"]).resolve() == model_dir.resolve() for row in entries):
        raise ValueError("The endpoint is not serving the profile's checkpoint and model name")
    output_dir.mkdir(parents=True, exist_ok=False)
    context = config["tokenization"]["context_length"]
    stride = config["tokenization"]["stride"]
    probe_ids = tokenizer.encode(PROBE, add_special_tokens=False).ids
    token_request = {"prompt": PROBE, "model": model, "add_special_tokens": False}
    token_response = _post(f"{url}/tokenize", token_request)
    write_json(output_dir / "tokenizer_probe.json", {"request": token_request, "response": token_response})
    if probe_ids != token_response["tokens"] or len(probe_ids) < 3:
        raise ValueError("Server and pinned local tokenizer disagree on the probe")

    target_digest = hashlib.sha256()
    documents_scored = []
    raw_path = output_dir / "windows.jsonl.gz"
    with gzip.open(raw_path, "wt", encoding="utf-8") as raw:
        def score(doc_id: str, ids: list[int], start: int, target: int, end: int, *, probe: bool = False):
            payload = {
                "model": model, "prompt": ids[start:end], "prompt_logprobs": 1,
                "max_tokens": 1, "temperature": 0, "add_special_tokens": False,
            }
            span = {"document": doc_id, "start": start, "first_target": target, "end": end}
            mask = [pos >= target for pos in range(start, end)]
            record = {**span, "probe": probe, "request": payload}
            try:
                response = _post(f"{url}/v1/completions", payload)
                record["response"] = response
                result = score_response(response, model, payload["prompt"], mask)
            except Exception as error:
                print(json.dumps({**record, "error": str(error)}), file=raw)
                raise
            if not probe:
                target_digest.update(json.dumps([span, payload["prompt"]], separators=(",", ":")).encode() + b"\n")
            print(json.dumps({**record, "sum_nll": result[0], "scored_tokens": result[1]}, allow_nan=False), file=raw)
            return result

        probe_length = context + min(stride, 8)
        long_probe = (probe_ids * math.ceil(probe_length / len(probe_ids)))[:probe_length]
        probe_metrics = aggregate(
            score("capability_probe", long_probe, *span, probe=True)
            for span in rolling_windows(probe_length, context, stride)
        )
        if probe_metrics["scored_tokens"] != probe_length - 1:
            raise ValueError("Rolling likelihood probe did not score each target once")
        write_json(output_dir / "acceptance.json", {
            "status": "passed", "artifact_id": artifact["artifact_id"], "rolling_probe": probe_metrics,
        })

        for doc in documents:
            ids = tokenizer.encode(doc["text"], add_special_tokens=False).ids
            expected = max(0, len(ids) - 1)
            parts = [score(doc["id"], ids, *span) for span in rolling_windows(len(ids), context, stride)]
            count = sum(count for _, count in parts)
            if count != expected:
                raise ValueError(f"Unexpected target count for {doc['id']}")
            documents_scored.append({
                "id": doc["id"], "tokens": len(ids), "scored_tokens": count,
                "sum_nll": math.fsum(nll for nll, _ in parts),
            })

    totals = aggregate((row["sum_nll"], row["scored_tokens"]) for row in documents_scored if row["scored_tokens"])
    expected_tokens = config["dataset"].get("expected_scored_tokens", totals["scored_tokens"])
    if totals["scored_tokens"] != expected_tokens:
        raise ValueError(f"Expected {expected_tokens} scored corpus tokens, got {totals['scored_tokens']}")
    result = {
        "schema_version": 1, "status": "completed", "metric_unit": config["likelihood"]["unit"],
        **identity(artifact), **totals,
        "scope": config["scope"], "quality_config_id": config["quality_config_id"],
        "evaluation_config_sha256": sha256(evaluation_config),
        "loader_profile_sha256": sha256(loader_profile), "artifact_manifest_sha256": sha256(artifact_manifest),
        "dataset": config["dataset"], "tokenizer": config["tokenizer"], "tokenization": config["tokenization"],
        "calibration_isolation": config["calibration_isolation"], "scoring_input_sha256": target_digest.hexdigest(),
        "loader_mode": profile["loader_mode"], "runtime": profile["runtime"],
        "server_runtime": profile["server_runtime"],
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "native_task_metrics": {}, "documents": documents_scored,
        "measurement_sources": {
            name: {"path": str(path.resolve()), "sha256": sha256(path)}
            for name, path in {
                "windows": raw_path, "acceptance": output_dir / "acceptance.json",
                "tokenizer_probe": output_dir / "tokenizer_probe.json",
                "loader_profile": loader_profile, "quality_config": evaluation_config,
                "artifact_manifest": artifact_manifest,
            }.items()
        },
    }
    path = output_dir / "quality.json"
    temporary = path.with_suffix(".tmp")
    write_json(temporary, result)
    temporary.replace(path)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("artifact-manifest", "loader-profile", "evaluation-config", "output-dir"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    args = parser.parse_args(argv)
    print(run_quality(args.artifact_manifest, args.loader_profile, args.evaluation_config, args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
