"""Build dequantize-on-load runtime views for grouped variants the pinned vLLM cannot load.

A view is a directory of symlinks to the artifact's unchanged weight files plus a
``config.json`` without ``quantization_config`` and ``member1-dequant-map.json``
listing each quantized tensor's format and source shape. The artifact itself is
not modified. Serve the view with ``vllm_shim`` on PYTHONPATH and
``CHONK_DEQUANT_MAP`` pointing at the map (see ``smoke_grouped.sbatch``).
"""

import argparse
import json
import os
from pathlib import Path

from .safetensors_io import read_header

MAP_NAME = "member1-dequant-map.json"


def _source_shapes(source_dir: Path, names: set[str]) -> dict[str, list[int]]:
    index = json.loads((source_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    shapes: dict[str, list[int]] = {}
    for shard in sorted({index[name] for name in names}):
        header = read_header(source_dir / shard)[0]
        for name in names & header.keys():
            shapes[name] = list(header[name].shape)
    missing = names - shapes.keys()
    if missing:
        raise ValueError(f"Source shapes missing for {sorted(missing)[:3]}")
    return shapes


def build_view(artifact_dir: Path, view_dir: Path) -> dict:
    artifact = json.loads((artifact_dir / "artifact.json").read_text(encoding="utf-8"))
    precision = artifact["precision"]
    if precision not in ("fp8", "fp4"):
        raise ValueError(f"{artifact_dir.name}: nothing to dequantize for precision {precision}")
    weights = artifact_dir / "weights"
    bases: set[str] = set()
    for shard in sorted(weights.glob("*.safetensors")):
        for name in read_header(shard)[0]:
            if name.endswith(".weight_scale"):
                bases.add(name.removesuffix(".weight_scale"))
    if len(bases) != artifact["coverage"]["quantized_tensor_count"]:
        raise ValueError(f"{artifact_dir.name}: found {len(bases)} quantized tensors, "
                         f"manifest says {artifact['coverage']['quantized_tensor_count']}")
    shapes = _source_shapes(Path(artifact["source_checkpoint"]["path"]), {f"{b}.weight" for b in bases})
    view_dir.mkdir(parents=True, exist_ok=False)
    for entry in sorted(weights.iterdir()):
        if entry.name != "config.json":
            os.symlink(entry.resolve(), view_dir / entry.name)
    config = json.loads((weights / "config.json").read_text(encoding="utf-8"))
    config.pop("quantization_config")
    (view_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    mapping = {"schema_version": 1, "artifact_id": artifact["artifact_id"], "variant_id": artifact_dir.name,
               "adapter": "dequantize_on_load_bf16", "tensors": {
                   base: {"format": precision, "shape": shapes[f"{base}.weight"]} for base in sorted(bases)}}
    (view_dir / MAP_NAME).write_text(json.dumps(mapping, indent=1) + "\n", encoding="utf-8")
    return {"variant_id": artifact_dir.name, "tensors": len(bases), "view": str(view_dir)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--view-root", type=Path, required=True)
    parser.add_argument("variants", nargs="+")
    args = parser.parse_args()
    for variant in args.variants:
        print(json.dumps(build_view(args.artifact_root / variant, args.view_root / variant)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
