"""Token-level likelihood and causal rolling windows for the vLLM API."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence


def rolling_windows(length: int, context: int, stride: int) -> Iterator[tuple[int, int, int]]:
    """Yield (prompt start, first scored position, prompt end), with an exclusive end."""
    if not 1 <= stride < context:
        raise ValueError("Stride must leave at least one unscored context token")
    if length < 2:
        return
    end = min(context, length)
    yield 0, 1, end
    while end < length:
        target, end = end, min(end + stride, length)
        yield max(0, end - context), target, end


def nll_from_logprobs(values: Sequence[float | None], mask: Sequence[bool]) -> tuple[float, int]:
    if len(values) != len(mask) or not any(mask):
        raise ValueError("Missing targets or mismatched likelihood/mask lengths")
    selected = [value for value, keep in zip(values, mask, strict=True) if keep]
    if any(type(value) not in (int, float) or not math.isfinite(value) or value > 0 for value in selected):
        raise ValueError("A scored token lacks a finite nonpositive natural log probability")
    return -math.fsum(selected), len(selected)


def aggregate(parts: Iterable[tuple[float, int]]) -> dict:
    parts = list(parts)
    if any(type(count) is not int or count <= 0 or not math.isfinite(nll) or nll < 0 for nll, count in parts):
        raise ValueError("Invalid window or document totals")
    count = sum(count for _, count in parts)
    if not count:
        raise ValueError("No scored tokens")
    sum_nll = math.fsum(nll for nll, _ in parts)
    loss = sum_nll / count
    perplexity = math.exp(loss)
    return dict(sum_nll=sum_nll, scored_tokens=count, loss=loss, perplexity=perplexity)


def score_response(response: dict, model: str, ids: list[int], mask: list[bool]) -> tuple[float, int]:
    if not ids or len(mask) != len(ids) or mask[0]:
        raise ValueError("First prompt token is context and cannot be scored")
    if response.get("model") != model or response.get("usage", {}).get("prompt_tokens") != len(ids):
        raise ValueError("Served model or prompt length differs from the request")
    choices = response.get("choices", [])
    if len(choices) != 1:
        raise ValueError("Expected exactly one completion choice")
    entries = choices[0].get("prompt_logprobs")
    if not isinstance(entries, list) or len(entries) != len(ids) or entries[0] is not None:
        raise ValueError("Expected one prompt-logprob entry per token, with null first entry")
    values = [None] * len(ids)
    for i, (token, entry) in enumerate(zip(ids[1:], entries[1:], strict=True), 1):
        match = entry.get(str(token)) if isinstance(entry, dict) else None
        if not isinstance(match, dict) or "logprob" not in match:
            raise ValueError(f"Missing observed token ID at prompt position {i}")
        values[i] = match["logprob"]
    return nll_from_logprobs(values, mask)
