"""Static and numerical validation of an exported RTN W8A16/W4A16 artifact.

Read-only with respect to the artifact: the report is written to a separate,
new ``output_dir``. CPU only; no model load, no GPU, no job submission.

Checks (each recorded as ``passed`` / ``failed`` / ``not_run`` with details):

1. ``manifest``     required fields, status, format/bit width.
2. ``hashes``       index and every shard SHA256 against the manifest/inventory.
3. ``config``       ``quantization_config`` matches the manifest.
4. ``structure``    every quantized module has packed/scale/shape tensors with
                    consistent dtypes and shapes; index names match shard headers.
5. ``coverage``     against the source: every in-scope tensor quantized, every
                    other tensor present with identical dtype/shape.
6. ``numerics``     sampled matrices dequantized vs source BF16: per-element error
                    must not exceed half a quantization step; copied tensors sampled
                    for byte identity.
7. ``compressed_tensors_unpack``  if ``compressed_tensors``+``torch`` are
                    importable (e.g. inside the vLLM container), their unpacker must
                    reproduce our codes; otherwise ``not_run``.

Generation, tokenized requests and rolling likelihood stay ``not_run`` here:
they need Member 3's container load.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import pkgutil
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import yaml

from .export_checkpoint import (
    CHANNEL_GROUP_SIZE,
    FORMATS,
    INDEX_NAME,
    QUANT_SUFFIXES,
    Scheme,
    plan_shard,
)
from .rtn import dequantize, packed_cols, unpack_int32
from .safetensors_io import bf16_to_f32, file_sha256, read_array, read_header

ERROR_BOUND = 0.5 + 1e-6  # RTN with absmax/qmax scales never exceeds half a step


class Report:
    def __init__(self) -> None:
        self.checks: list[dict] = []

    def add(self, name: str, failures: list[str], details: dict | None = None, ran: bool = True) -> None:
        status = "not_run" if not ran else ("failed" if failures else "passed")
        self.checks.append({"check": name, "status": status, "failures": failures[:50],
                            "failure_count": len(failures), "details": details or {}})

    @property
    def passed(self) -> bool:
        return all(c["status"] != "failed" for c in self.checks)


def _sample(items: list, count: int) -> list:
    if count <= 0 or len(items) <= count:
        return items
    picks = np.linspace(0, len(items) - 1, count).round().astype(int)
    return [items[i] for i in sorted(set(picks.tolist()))]


def _scheme_from_manifest(q: dict) -> Scheme:
    return Scheme(q["format"], FORMATS[q["format"]], q.get("group_size"),
                  tuple(q.get("target_modules") or ()), tuple(q.get("excluded_modules") or ()))


def _check_manifest(manifest: dict, report: Report) -> bool:
    q = manifest.get("quantization") or {}
    failures = []
    if manifest.get("status") not in {"unverified", "validated"}:
        failures.append(f"status {manifest.get('status')!r} is not an exported artifact status")
    if manifest.get("artifact_kind") != "hf":
        failures.append("artifact_kind must be hf")
    if q.get("format") not in FORMATS or q.get("weight_dtype") != f"int{FORMATS.get(q.get('format'), 0)}":
        failures.append("quantization.format/weight_dtype missing or inconsistent")
    if q.get("method") != "rtn" or q.get("zero_point") != "none":
        failures.append("only symmetric RTN artifacts are understood by this validator")
    if not q.get("target_modules"):
        failures.append("quantization.target_modules is empty")
    for key in ("path", "index_sha256", "shards_manifest_path"):
        if not (manifest.get("checkpoint") or {}).get(key):
            failures.append(f"checkpoint.{key} missing")
    report.add("manifest", failures, {"artifact_id": manifest.get("artifact_id")})
    return not failures


def _check_hashes(weights: Path, manifest: dict, inventory: dict, report: Report) -> None:
    failures = []
    if file_sha256(weights / INDEX_NAME) != manifest["checkpoint"]["index_sha256"]:
        failures.append("index sha256 differs from manifest")
    for shard in inventory["shards"]:
        path = weights / shard["file"]
        if not path.is_file():
            failures.append(f"missing shard {shard['file']}")
        elif file_sha256(path) != shard["sha256"]:
            failures.append(f"sha256 mismatch for {shard['file']}")
    report.add("hashes", failures, {"shards": len(inventory["shards"])})


def _check_config(weights: Path, scheme: Scheme, report: Report) -> None:
    config = json.loads((weights / "config.json").read_text(encoding="utf-8"))
    qc = config.get("quantization_config") or {}
    groups = list((qc.get("config_groups") or {}).values())
    w = groups[0].get("weights", {}) if len(groups) == 1 else {}
    expected = {
        "num_bits": scheme.bits, "type": "int", "symmetric": True,
        "strategy": "channel" if scheme.group_size is None else "group",
        "group_size": CHANNEL_GROUP_SIZE if scheme.group_size is None else scheme.group_size,
    }
    failures = [f"weights.{k}={w.get(k)!r}, expected {v!r}" for k, v in expected.items() if w.get(k) != v]
    if qc.get("quant_method") != "compressed-tensors" or qc.get("format") != "pack-quantized":
        failures.append("quant_method/format must be compressed-tensors/pack-quantized")
    if len(groups) != 1:
        failures.append(f"expected one config group, found {len(groups)}")
    report.add("config", failures, {"quantization_config": qc})


def _check_structure(weights: Path, scheme: Scheme, report: Report) -> dict:
    """Return output headers, quantized module parts, and their unpacked shapes."""
    index = json.loads((weights / INDEX_NAME).read_text(encoding="utf-8"))["weight_map"]
    failures, headers, modules, shapes = [], {}, {}, {}
    for shard in sorted(set(index.values())):
        tensors, _ = read_header(weights / shard)
        for name, info in tensors.items():
            headers[name] = (weights / shard, info)
            if index.get(name) != shard:
                failures.append(f"{name} in {shard} but index says {index.get(name)}")
    failures += [f"{n} listed in index but absent from shards" for n in index if n not in headers]
    for name, entry in headers.items():
        module, _, suffix = name.rpartition(".")
        if suffix in QUANT_SUFFIXES:
            modules.setdefault(module, {})[suffix] = entry
    for module, parts in modules.items():
        if set(parts) != set(QUANT_SUFFIXES):
            failures.append(f"{module}: has {sorted(parts)}")
            continue
        path, shape_info = parts["weight_shape"]
        shape = tuple(int(x) for x in read_array(path, shape_info))
        *lead, rows, cols = shape
        groups = 1 if scheme.group_size is None else cols // max(scheme.group_size, 1)
        expected = {
            "weight_packed": ("I32", (*lead, rows, packed_cols(cols, scheme.bits))),
            "weight_scale": ("BF16", (*lead, rows, groups)),
            "weight_shape": ("I64", (len(shape),)),
        }
        for suffix, (dtype, dims) in expected.items():
            info = parts[suffix][1]
            if (info.dtype, info.shape) != (dtype, dims):
                failures.append(f"{module}.{suffix}: {info.dtype}{list(info.shape)} != {dtype}{list(dims)}")
        if scheme.group_size is not None and cols % scheme.group_size:
            failures.append(f"{module}: input dim {cols} not divisible by {scheme.group_size}")
        shapes[module] = shape
    report.add("structure", failures, {"tensors": len(headers), "quantized_modules": len(modules)})
    return {"modules": modules, "headers": headers, "shapes": shapes}


def _source_plans(source: Path, scheme: Scheme) -> list:
    index_path = source / INDEX_NAME
    shards = (
        sorted(set(json.loads(index_path.read_text(encoding="utf-8"))["weight_map"].values()))
        if index_path.is_file() else ["model.safetensors"]
    )
    return [(source / s, plan) for s in shards for plan in plan_shard(source / s, scheme)]


def _check_coverage(source_plans: list, layout: dict, report: Report) -> None:
    headers, modules = layout["headers"], layout["modules"]
    failures, expected_names = [], set()
    for _, plan in source_plans:
        if plan.module:
            expected_names.update(f"{plan.module}.{s}" for s in QUANT_SUFFIXES)
            if plan.module not in modules:
                failures.append(f"{plan.info.name}: in scope but not quantized")
            elif layout["shapes"].get(plan.module) != plan.info.shape:
                failures.append(f"{plan.module}: weight_shape differs from source {plan.info.shape}")
        else:
            expected_names.add(plan.info.name)
            out = headers.get(plan.info.name)
            if out is None:
                failures.append(f"{plan.info.name}: missing from artifact")
            elif (out[1].dtype, out[1].shape) != (plan.info.dtype, plan.info.shape):
                failures.append(f"{plan.info.name}: dtype/shape changed")
    failures += [f"{n}: not derived from any source tensor" for n in sorted(set(headers) - expected_names)]
    report.add("coverage", failures, {
        "source_tensors": len(source_plans),
        "quantized": sum(1 for _, p in source_plans if p.module),
    })


def _matrix(path: Path, info, lead: int | None) -> np.ndarray:
    array = read_array(path, info)
    return np.asarray(array if lead is None else array[lead])


def _check_numerics(source_plans: list, layout: dict, scheme: Scheme, samples: int,
                    report: Report) -> list[tuple]:
    modules, headers = layout["modules"], layout["headers"]
    failures, measured, checked = [], [], []
    quantized = [(p, plan) for p, plan in source_plans if plan.module in modules]
    for path, plan in _sample(quantized, samples):
        parts = modules[plan.module]
        lead_count = plan.info.shape[0] if len(plan.info.shape) == 3 else 1
        for lead in sorted({0, lead_count - 1}) if len(plan.info.shape) == 3 else [None]:
            weight = bf16_to_f32(_matrix(path, plan.info, lead))
            packed = _matrix(*parts["weight_packed"], lead)
            scale = _matrix(*parts["weight_scale"], lead)
            codes = unpack_int32(packed, scheme.bits, weight.shape[1])
            error = np.abs(dequantize(codes, scale) - weight)
            step = np.repeat(bf16_to_f32(scale), weight.shape[1] // scale.shape[1], axis=1)
            ratio = float(np.max(error / step))
            rel = float(np.linalg.norm(error) / max(np.linalg.norm(weight), 1e-30))
            label = plan.info.name + ("" if lead is None else f"[{lead}]")
            measured.append({"tensor": label, "max_error_over_step": ratio, "relative_frobenius_error": rel,
                             "max_abs_error": float(error.max())})
            checked.append((label, packed, codes))
            if ratio > ERROR_BOUND:
                failures.append(f"{label}: error {ratio:.4f} steps exceeds {ERROR_BOUND}")
    copied = [(p, plan) for p, plan in source_plans if plan.module is None]
    for path, plan in _sample(copied, samples):
        out_path, out_info = headers[plan.info.name]
        if hashlib.sha256(read_array(path, plan.info).tobytes()).digest() != hashlib.sha256(
            read_array(out_path, out_info).tobytes()
        ).digest():
            failures.append(f"{plan.info.name}: copied tensor bytes differ")
    report.add("numerics", failures, {"quantized_samples": measured,
                                      "copied_samples": min(len(copied), samples or len(copied))})
    return checked


UNPACKER_MODULES = (
    "compressed_tensors.compressors.quantized_compressors.pack_quantized",  # <= 0.12
    "compressed_tensors.compressors.pack_quantized",
    "compressed_tensors.compressors.quantized_compressors",
    "compressed_tensors.utils",
)


def _find_unpacker() -> tuple[str, Callable]:
    """Locate ``unpack_from_int32``; its module moved between compressed-tensors versions."""
    for name in UNPACKER_MODULES:
        try:
            return name, importlib.import_module(name).unpack_from_int32
        except (ImportError, AttributeError):
            continue
    package = importlib.import_module("compressed_tensors")
    for info in pkgutil.walk_packages(package.__path__, "compressed_tensors.", onerror=lambda _: None):
        try:
            module = importlib.import_module(info.name)
        except Exception:  # noqa: BLE001, S112 - optional submodules may need absent extras
            continue
        if hasattr(module, "unpack_from_int32"):
            return info.name, module.unpack_from_int32
    raise ImportError("unpack_from_int32 not found in compressed_tensors")


def _check_compressed_tensors(checked: list[tuple], scheme: Scheme, report: Report) -> None:
    try:
        torch = importlib.import_module("torch")
        module_name, unpack = _find_unpacker()
    except ImportError as error:
        report.add("compressed_tensors_unpack", [], {"reason": f"unavailable: {error}"}, ran=False)
        return
    failures = []
    for label, packed, codes in checked:
        theirs = unpack(torch.from_numpy(np.array(packed, copy=True)), scheme.bits,
                        torch.Size(codes.shape)).numpy()
        if not np.array_equal(theirs.astype(np.int8), codes):
            failures.append(f"{label}: compressed_tensors unpack differs from exporter codes")
    version = getattr(importlib.import_module("compressed_tensors"), "__version__", None)
    report.add("compressed_tensors_unpack", failures,
               {"version": version, "module": module_name, "matrices": len(checked)})


def validate_checkpoint(
    artifact_manifest: Path, loader_profile: Path, output_dir: Path, samples: int = 16
) -> Path:
    """Validate an artifact and return the path of a new ``validation-report.json``."""
    report_path = output_dir / "validation-report.json"
    if report_path.exists():
        raise ValueError(f"{report_path} already exists; use a new output directory")
    manifest = json.loads(artifact_manifest.read_text(encoding="utf-8"))
    profile_text = loader_profile.read_bytes()
    profile = yaml.safe_load(profile_text) or {}
    report = Report()
    if _check_manifest(manifest, report):
        scheme = _scheme_from_manifest(manifest["quantization"])
        weights = Path(manifest["checkpoint"]["path"])
        inventory = json.loads(Path(manifest["checkpoint"]["shards_manifest_path"]).read_text(encoding="utf-8"))
        _check_hashes(weights, manifest, inventory, report)
        _check_config(weights, scheme, report)
        layout = _check_structure(weights, scheme, report)
        source = Path(manifest["source_checkpoint"]["path"])
        if source.is_dir():
            plans = _source_plans(source, scheme)
            _check_coverage(plans, layout, report)
            checked = _check_numerics(plans, layout, scheme, samples, report)
            _check_compressed_tensors(checked, scheme, report)
        else:
            for name in ("coverage", "numerics", "compressed_tensors_unpack"):
                report.add(name, [], {"reason": f"source {source} unavailable"}, ran=False)
    result = {
        "artifact_id": manifest.get("artifact_id"),
        "artifact_manifest_sha256": file_sha256(artifact_manifest),
        "loader_profile": {
            "path": str(loader_profile),
            "sha256": hashlib.sha256(profile_text).hexdigest(),
            "status": profile.get("status"),
            "artifact_id": profile.get("artifact_id"),
        },
        "static_check": "passed" if report.passed else "failed",
        "capabilities": {"generation": "not_run", "tokenized_requests": "not_run",
                         "rolling_loglikelihood": "not_run", "native_eval": "not_run"},
        "checks": report.checks,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with report_path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(result, indent=2) + "\n")
    return report_path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate an RTN W8A16/W4A16 artifact (static + sampled numerical checks)."
    )
    parser.add_argument("--artifact-manifest", type=Path, required=True)
    parser.add_argument("--loader-profile", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=16,
                        help="quantized and copied tensors compared to the source (0 = all)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        path = validate_checkpoint(args.artifact_manifest, args.loader_profile, args.output_dir, args.samples)
    except (ValueError, FileNotFoundError) as error:
        print(f"validation failed to run: {error}", file=sys.stderr)
        return 2
    print(path)
    status = json.loads(path.read_text(encoding="utf-8"))["static_check"]
    print(f"static_check: {status}")
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
