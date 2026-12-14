"""Freeze and verify the exact corpus used by every grouped Chonk variant."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path


def read_config(path: Path) -> dict:
    contents = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        return json.loads(contents)
    import yaml

    return yaml.safe_load(contents)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def document_order(documents: list[dict]) -> str:
    ids = json.dumps([doc["id"] for doc in documents], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(ids.encode()).hexdigest()


def validate_protocol(config: dict) -> None:
    dataset, tokenizer, rules = (config[key] for key in ("dataset", "tokenizer", "tokenization"))
    if config["schema_version"] != 1 or config["scope"] not in {"pilot", "benchmark"}:
        raise ValueError("Unsupported quality protocol version or scope")
    if not re.fullmatch(r"[0-9a-f]{40}", dataset["revision"]):
        raise ValueError("Dataset revision must be a pinned commit")
    if not re.fullmatch(r"[0-9a-f]{64}", dataset["source_sha256"]):
        raise ValueError("The reviewed dataset source SHA256 is required")
    if not re.fullmatch(r"[0-9a-f]{64}", tokenizer["sha256"]) or tokenizer["add_special_tokens"] is not False:
        raise ValueError("Use a pinned tokenizer with special-token insertion disabled")
    context, stride = rules["context_length"], rules["stride"]
    if not all(type(x) is int for x in (context, stride, rules["server_context_length"])):
        raise ValueError("Context and stride must be integers")
    if not 1 <= stride < context < rules["server_context_length"]:
        raise ValueError("Require 1 <= stride < prompt context < server context")
    if (rules["normalization"], rules["padding"], rules["target_mask"]) != (
        "tokenizer_only", "none", "each_document_token_after_first_once"
    ):
        raise ValueError("Unsupported normalization, padding, or masking policy")
    if config["likelihood"] != {
        "backend": "vllm_prompt_logprobs",
        "unit": "natural_log_nll_per_token",
        "reduction": "token_weighted_microaverage",
    } or config["calibration_isolation"] != {"method": "no_calibration"}:
        raise ValueError("Unsupported likelihood or calibration policy")
    limit = dataset["document_limit"]
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("The document limit must be a positive integer")
    for field in ("expected_document_count", "expected_scored_tokens"):
        if field in dataset and (type(dataset[field]) is not int or dataset[field] <= 0):
            raise ValueError(f"{field} must be a positive integer")


def wikitext_articles(rows: list[str]) -> list[dict]:
    documents = []
    heading = re.compile(r"\s*=\s+[^=].*?\s+=\s*")
    article_start, parts = None, []
    for index, row in enumerate(rows):
        if heading.fullmatch(row) and not row.strip().startswith("= ="):
            if article_start is not None:
                documents.append({"id": f"validation:{article_start}", "text": "".join(parts)})
            article_start, parts = index, []
        if article_start is None and row.strip():
            raise ValueError("WikiText contains content before the first article heading")
        parts.append(row)
    if article_start is not None:
        documents.append({"id": f"validation:{article_start}", "text": "".join(parts)})
    return documents


def freeze(protocol: Path, source: Path, output: Path, pilot_documents: int | None = None) -> Path:
    config = read_config(protocol)
    validate_protocol(config)
    dataset = config["dataset"]
    if sha256(source) != dataset["source_sha256"]:
        raise ValueError("Corpus source differs from the reviewed source SHA256")
    if pilot_documents is not None:
        if pilot_documents < 1:
            raise ValueError("Pilot document count must be positive")
        config["scope"] = "pilot"
        config["quality_config_id"] += f"-pilot-{pilot_documents}"
        dataset["document_limit"] = pilot_documents
        dataset.pop("expected_document_count", None)
        dataset.pop("expected_scored_tokens", None)
    if dataset["layout"] == "wikitext_articles":
        import pyarrow.parquet as parquet

        documents = wikitext_articles(parquet.read_table(source, columns=["text"])["text"].to_pylist())
        documents = documents[:dataset["document_limit"]]
    elif dataset["layout"] == "jsonl_gzip":
        documents = []
        with gzip.open(source, "rt", encoding="utf-8") as stream:
            for index, line in enumerate(stream):
                text = json.loads(line)["text"]
                if text.strip():
                    documents.append({"id": f"{dataset['split']}:{index}", "text": text})
                if len(documents) == dataset["document_limit"]:
                    break
    else:
        raise ValueError(f"Unknown dataset layout: {dataset['layout']}")
    if not documents or (dataset["document_limit"] is not None and len(documents) != dataset["document_limit"]):
        raise ValueError("Dataset does not contain the requested documents")
    if len(documents) != dataset.get("expected_document_count", len(documents)):
        raise ValueError("Extracted document count differs from the protocol")
    output.mkdir(parents=True, exist_ok=False)
    corpus = output / "documents.jsonl"
    with corpus.open("w", encoding="utf-8", newline="\n") as stream:
        for doc in documents:
            print(json.dumps(doc, ensure_ascii=False, separators=(",", ":")), file=stream)
    dataset.update(
        documents=corpus.name,
        document_count=len(documents),
        content_sha256=sha256(corpus),
        document_order_sha256=document_order(documents),
    )
    path = output / "quality_config.json"
    write_json(path, config)
    return path


def load_frozen(path: Path) -> tuple[dict, list[dict]]:
    config = read_config(path)
    validate_protocol(config)
    dataset = config["dataset"]
    corpus = path.parent / dataset["documents"]
    if sha256(corpus) != dataset["content_sha256"]:
        raise ValueError("Frozen corpus content hash mismatch")
    with corpus.open(encoding="utf-8") as stream:
        documents = [json.loads(line) for line in stream]
    ids = [doc["id"] for doc in documents]
    if not documents or len(documents) != dataset["document_count"] or len(set(ids)) != len(ids):
        raise ValueError("Frozen corpus document count or uniqueness mismatch")
    if len(documents) != dataset.get("expected_document_count", len(documents)):
        raise ValueError("Frozen document count differs from the protocol")
    if document_order(documents) != dataset["document_order_sha256"]:
        raise ValueError("Frozen corpus document order hash mismatch")
    return config, documents


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=Path(__file__).with_name("quality_protocol.v1.yaml"))
    parser.add_argument("--pilot-documents", type=int)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(freeze(args.protocol, args.source, args.output, args.pilot_documents))


if __name__ == "__main__":
    main()
