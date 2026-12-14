"""Canonical, CPU-only weight-group selection for Chonk experiments.

The selector is deliberately a small metadata layer.  It does not load a model,
read checkpoint payloads, choose a quantization algorithm, or assert that a
particular vLLM/Transformer Engine kernel can consume an artifact.

``WeightGroup.leaves`` contains suffixes relative to
``model.layers.<layer_index>.`` and excludes the final ``.weight`` suffix.  The
full-attention Q/K/V leaves are stored separately in HF but form one logical
group; the runtime may fuse them later.  A few aliases are retained because
the conversion and runtime use both fused and split projection spellings.  The
canonical experiment identity remains the group ID, not an alias.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

_VALID_LAYER_TYPES = frozenset({"full_attention", "linear_attention"})
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(?P<index>\d+)\.(?P<suffix>.+)$")
_LAYER_MARKER_RE = re.compile(r"(?:^|\.)layers\.(?P<index>[^.]+)\.")


@dataclass(frozen=True)
class WeightGroup:
    """One mutually exclusive family of matrix weights.

    ``family`` is one of ``moe``, ``attention``, or ``kda``.  ``leaves`` are
    metadata/display names; selection uses the private anchored matchers below
    so a tensor must match the complete leaf and must end in ``.weight``.
    """

    id: str
    family: str
    description: str
    leaves: tuple[str, ...]


GROUPS: tuple[WeightGroup, ...] = (
    WeightGroup(
        "moe_shared_input",
        "moe",
        "Shared-expert gate/up input projections.",
        (
            "mlp.shared_experts.gate_up_proj",
            "mlp.shared_experts.gate_proj",
            "mlp.shared_experts.up_proj",
        ),
    ),
    WeightGroup(
        "moe_shared_output",
        "moe",
        "Shared-expert down projection.",
        ("mlp.shared_experts.down_proj",),
    ),
    WeightGroup(
        "moe_router",
        "moe",
        "MoE router gate weight; quantile-balancing beta is excluded.",
        ("mlp.gate",),
    ),
    WeightGroup(
        "moe_latent_down",
        "moe",
        "Routed-MoE latent down projection.",
        ("mlp.latent_down_proj",),
    ),
    WeightGroup(
        "moe_expert_input",
        "moe",
        "Per-expert gate/up input projections.",
        (
            "mlp.experts.<expert>.gate_up_proj",
            "mlp.experts.<expert>.gate_proj",
            "mlp.experts.<expert>.up_proj",
        ),
    ),
    WeightGroup(
        "moe_expert_output",
        "moe",
        "Per-expert down projection.",
        ("mlp.experts.<expert>.down_proj",),
    ),
    WeightGroup(
        "moe_latent_up",
        "moe",
        "Routed-MoE latent up projection.",
        ("mlp.latent_up_proj",),
    ),
    WeightGroup(
        "attention_qkv",
        "attention",
        "Regular full-attention fused Q/K/V projection.",
        ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.qkv_proj"),
    ),
    WeightGroup(
        "attention_output",
        "attention",
        "Regular full-attention output projection.",
        ("self_attn.o_proj",),
    ),
    WeightGroup(
        "attention_gate",
        "attention",
        "Regular full-attention output-gate projection.",
        ("self_attn.g_proj",),
    ),
    WeightGroup(
        "kda_qkv",
        "kda",
        "KDA fused Q/K/V projection.",
        (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.qkv_proj",
            "self_attn.in_proj",
            "self_attn.in_proj_qkv",
        ),
    ),
    WeightGroup(
        "kda_beta",
        "kda",
        "KDA beta projection.",
        ("self_attn.b_proj", "self_attn.beta_proj", "self_attn.in_proj_b", "self_attn.beta"),
    ),
    WeightGroup(
        "kda_decay_input",
        "kda",
        "KDA decay input factor f_a.",
        ("self_attn.f_a_proj", "self_attn.a_proj", "self_attn.in_proj_a", "self_attn.f_a"),
    ),
    WeightGroup(
        "kda_decay_output",
        "kda",
        "KDA decay output factor f_b.",
        ("self_attn.f_b_proj", "self_attn.in_proj_f_b", "self_attn.f_b"),
    ),
    WeightGroup(
        "kda_gate_input",
        "kda",
        "KDA output-gate input factor g_a.",
        ("self_attn.g_a_proj", "self_attn.in_proj_g_a", "self_attn.g_a"),
    ),
    WeightGroup(
        "kda_gate_output",
        "kda",
        "KDA output-gate output factor g_b.",
        ("self_attn.g_b_proj", "self_attn.in_proj_g_b", "self_attn.g_b"),
    ),
    WeightGroup(
        "kda_output",
        "kda",
        "KDA output projection.",
        ("self_attn.o_proj", "self_attn.out_proj"),
    ),
    WeightGroup(
        "kda_convolution",
        "kda",
        "Combined KDA q/k/v convolution projection.",
        ("self_attn.q_conv1d", "self_attn.k_conv1d", "self_attn.v_conv1d", "self_attn.conv1d"),
    ),
)


_GROUP_BY_ID = {group.id: group for group in GROUPS}

# Matchers operate on the path after ``model.layers.<index>.``.  Every matcher
# is anchored so ``mlp.gate.qb_beta`` cannot fall into the router group and
# dense ``mlp.gate_proj`` cannot fall into a shared-expert group.
_MATCHERS: dict[str, re.Pattern[str]] = {
    "moe_shared_input": re.compile(r"mlp\.shared_experts\.(?:gate_up_proj|gate_proj|up_proj)"),
    "moe_shared_output": re.compile(r"mlp\.shared_experts\.down_proj"),
    "moe_router": re.compile(r"mlp\.gate"),
    "moe_latent_down": re.compile(r"mlp\.latent_down_proj"),
    "moe_expert_input": re.compile(r"mlp\.experts\.\d+\.(?:gate_up_proj|gate_proj|up_proj)"),
    "moe_expert_output": re.compile(r"mlp\.experts\.\d+\.down_proj"),
    "moe_latent_up": re.compile(r"mlp\.latent_up_proj"),
    "attention_qkv": re.compile(r"self_attn\.(?:q_proj|k_proj|v_proj|qkv_proj)"),
    "attention_output": re.compile(r"self_attn\.o_proj"),
    "attention_gate": re.compile(r"self_attn\.g_proj"),
    "kda_qkv": re.compile(r"self_attn\.(?:q_proj|k_proj|v_proj|qkv_proj|in_proj|in_proj_qkv)"),
    "kda_beta": re.compile(r"self_attn\.(?:b_proj|beta_proj|in_proj_b|beta)"),
    "kda_decay_input": re.compile(r"self_attn\.(?:f_a_proj|a_proj|in_proj_a|f_a)"),
    "kda_decay_output": re.compile(r"self_attn\.(?:f_b_proj|in_proj_f_b|f_b)"),
    "kda_gate_input": re.compile(r"self_attn\.(?:g_a_proj|in_proj_g_a|g_a)"),
    "kda_gate_output": re.compile(r"self_attn\.(?:g_b_proj|in_proj_g_b|g_b)"),
    "kda_output": re.compile(r"self_attn\.(?:o_proj|out_proj)"),
    "kda_convolution": re.compile(r"self_attn\.(?:q_conv1d|k_conv1d|v_conv1d|conv1d)"),
}

_ATTENTION_GROUPS = frozenset(
    group.id for group in GROUPS if group.family == "attention"
)
_KDA_GROUPS = frozenset(group.id for group in GROUPS if group.family == "kda")


def _assert_catalogue() -> None:
    """Fail at import time if a new group is missing a matcher or overlaps."""

    ids = [group.id for group in GROUPS]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Weight-group IDs must be unique")
    if set(ids) != set(_MATCHERS):
        missing = sorted(set(ids) - set(_MATCHERS))
        extra = sorted(set(_MATCHERS) - set(ids))
        raise RuntimeError(f"Weight-group matcher mismatch: missing={missing}, extra={extra}")

    leaves = {leaf for group in GROUPS for leaf in group.leaves}
    for layer_type in _VALID_LAYER_TYPES:
        for leaf in leaves:
            matches = []
            for group in GROUPS:
                if group.family == "attention" and layer_type != "full_attention":
                    continue
                if group.family == "kda" and layer_type != "linear_attention":
                    continue
                if _MATCHERS[group.id].fullmatch(leaf):
                    matches.append(group.id)
            if len(matches) > 1:
                raise RuntimeError(
                    f"Weight-group overlap for {layer_type} {leaf!r}: {matches}"
                )


_assert_catalogue()


def get_group(group_id: str) -> WeightGroup:
    """Return the immutable group definition for ``group_id``.

    ``KeyError`` is intentional for unknown IDs so a typo cannot silently turn
    a requested quantization scope into a baseline run.
    """

    try:
        return _GROUP_BY_ID[group_id]
    except KeyError as exc:
        raise KeyError(f"Unknown Chonk weight group: {group_id!r}") from exc


def _validate_layer_types(layer_types: Sequence[str]) -> tuple[str, ...]:
    if isinstance(layer_types, (str, bytes)):
        raise TypeError("layer_types must be a sequence of attention-type strings")
    try:
        values = tuple(layer_types)
    except TypeError as exc:
        raise TypeError("layer_types must be a sequence of attention-type strings") from exc
    if not values:
        raise ValueError("layer_types must contain at least one layer")
    for index, value in enumerate(values):
        if value not in _VALID_LAYER_TYPES:
            allowed = ", ".join(sorted(_VALID_LAYER_TYPES))
            raise ValueError(
                f"Invalid layer_types[{index}]={value!r}; expected one of {allowed}"
            )
    return values


def _layer_suffix(name: str, layer_types: tuple[str, ...]) -> tuple[int, str] | None:
    if not name.endswith(".weight"):
        return None
    match = _LAYER_RE.search(name.removesuffix(".weight"))
    if match is None:
        marker = _LAYER_MARKER_RE.search(name)
        if marker is not None:
            raise ValueError(f"Tensor has an invalid layer index: {name!r}")
        return None
    index = int(match.group("index"))
    if index >= len(layer_types):
        raise ValueError(
            f"Tensor layer index {index} is outside layer_types length {len(layer_types)}: {name!r}"
        )
    return index, match.group("suffix")


def group_for_tensor(name: str, layer_types: Sequence[str]) -> str | None:
    """Return the canonical group ID for one HF tensor, or ``None``.

    Only matrix tensors ending in ``.weight`` are candidates.  Attention and
    KDA use the same HF ``self_attn`` namespace, so ``layer_types[index]`` is
    required to disambiguate them.  Non-attention MoE scopes are independent of
    that schedule, but the schedule is still validated and the layer index is
    still bounds-checked.
    """

    validated = _validate_layer_types(layer_types)
    located = _layer_suffix(name, validated)
    if located is None:
        return None
    index, suffix = located
    layer_type = validated[index]

    candidates: list[str] = []
    for group in GROUPS:
        if group.family == "attention" and layer_type != "full_attention":
            continue
        if group.family == "kda" and layer_type != "linear_attention":
            continue
        if _MATCHERS[group.id].fullmatch(suffix):
            candidates.append(group.id)
    if len(candidates) > 1:
        raise RuntimeError(f"Overlapping weight groups for {name!r}: {candidates}")
    return candidates[0] if candidates else None


def select_group(group_id: str, name: str, layer_types: Sequence[str]) -> bool:
    """Return whether ``name`` belongs to exactly ``group_id``."""

    get_group(group_id)
    return group_for_tensor(name, layer_types) == group_id


__all__ = ["GROUPS", "WeightGroup", "get_group", "group_for_tensor", "select_group"]
