"""Render or submit a Spellbook inference server."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path
from typing import TypeAlias

from dotenv import load_dotenv
from tools.inference.megatron_server import (
    MegatronServerConfig,
)
from tools.inference.megatron_server import (
    render as render_megatron,
)
from tools.inference.megatron_server import (
    submit as submit_megatron,
)
from tools.inference.vllm_pd_server import (
    VLLMPDServerConfig,
)
from tools.inference.vllm_pd_server import (
    render as render_vllm_pd,
)
from tools.inference.vllm_pd_server import (
    submit as submit_vllm_pd,
)
from tools.inference.vllm_server import (
    VLLMServerConfig,
)
from tools.inference.vllm_server import (
    render as render_vllm,
)
from tools.inference.vllm_server import (
    submit as submit_vllm,
)

InferenceConfig: TypeAlias = (
    MegatronServerConfig | VLLMServerConfig | VLLMPDServerConfig
)


_CONFIG_TYPES = (MegatronServerConfig, VLLMServerConfig, VLLMPDServerConfig)


def render_config(config: InferenceConfig) -> str:
    if isinstance(config, MegatronServerConfig):
        return render_megatron(config)
    if isinstance(config, VLLMServerConfig):
        return render_vllm(config)
    return render_vllm_pd(config)


def submit_config(config: InferenceConfig) -> str:
    if isinstance(config, MegatronServerConfig):
        return submit_megatron(config)
    if isinstance(config, VLLMServerConfig):
        return submit_vllm(config)
    return submit_vllm_pd(config)


def load_config(path: str, model: str, step: int | None = None) -> InferenceConfig:
    config_path = Path(path).expanduser().resolve()
    spec = importlib.util.spec_from_file_location("_inference_config", config_path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Cannot import inference config: {config_path}")

    module = importlib.util.module_from_spec(spec)
    search_paths = [str(config_path.parent), str(config_path.parent.parent)]
    sys.path[:0] = search_paths
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.path[: len(search_paths)]

    builder = getattr(module, "build_inference_config", None)
    if not callable(builder):
        raise SystemExit(
            f"{config_path} must define build_inference_config(model, step)"
        )
    config = builder(model, step)
    if not isinstance(config, _CONFIG_TYPES):
        expected = ", ".join(config_type.__name__ for config_type in _CONFIG_TYPES)
        raise SystemExit(f"build_inference_config() must return one of: {expected}")
    if isinstance(config, MegatronServerConfig) and step is None:
        raise SystemExit("--step is required for MegatronServerConfig")
    return config


def render_to_file(config: InferenceConfig, output_dir: str) -> Path:
    path = Path(output_dir).expanduser() / f"{config.name}.sbatch"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_config(config))
    return path


def main() -> None:
    load_dotenv(override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("render", "submit"))
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--model", required=True, help="Model name, path, or Hugging Face ID"
    )
    parser.add_argument(
        "--step", type=int, help="Required only for Megatron checkpoints"
    )
    parser.add_argument(
        "--output-dir",
        default=str(
            Path(os.environ.get("SCRATCH", "/tmp")) / "tmp/apertus2-inference/rendered"
        ),
    )
    args = parser.parse_args()

    config = load_config(args.config, args.model, args.step)
    if args.command == "render":
        print(render_to_file(config, args.output_dir))
    else:
        submit_config(config)


if __name__ == "__main__":
    main()
