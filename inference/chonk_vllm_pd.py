"""Render or submit disaggregated Chonk vLLM serving through Spellbook."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from tools.inference.vllm_pd_server import VLLMPDServerConfig, render, submit

from inference.chonk_vllm import build_config as build_vllm_config

PROXY_SCRIPT = Path(__file__).resolve().parent / "vendor/vllm/disagg_proxy_multiturn.py"


def build_config(model: str, max_model_len: int) -> VLLMPDServerConfig:
    base = build_vllm_config(model, max_model_len)
    return VLLMPDServerConfig(
        name="chonk-vllm-pd",
        model=base.model,
        served_model_name=base.served_model_name,
        proxy_script=os.environ.get("VLLM_PD_PROXY_SCRIPT", str(PROXY_SCRIPT)),
        proxy_health_path="/health",
        prefill_nodes=2,
        decode_nodes=2,
        gpus_per_node=4,
        vllm_args={
            "dtype": "bfloat16",
            "trust_remote_code": True,
            "load_format": "runai_streamer",
            "model_loader_extra_config": json.dumps(
                {"distributed": True, "concurrency": 16}
            ),
            "max_model_len": max_model_len,
            "gpu_memory_utilization": 0.8,
        },
        uccl_dispatch_config="24,12,512,32,512",
        uccl_combine_config="24,2,512,24,512",
        account=base.account,
        partition=base.partition,
        log_dir=str(Path(os.environ["SCRATCH"]) / "tmp/chonk-vllm-pd/slurm_logs"),
        container_edf=base.container_edf,
        container_mounts=base.container_mounts,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("render", "submit"))
    parser.add_argument(
        "--model", required=True, help="Completed local Chonk HF export"
    )
    parser.add_argument("--max-model-len", type=int, default=4096)
    args = parser.parse_args()
    config = build_config(args.model, args.max_model_len)
    if args.command == "render":
        print(render(config), end="")
    else:
        submit(config)


if __name__ == "__main__":
    main()
