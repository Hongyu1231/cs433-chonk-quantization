"""Read-only Clariden login-node discovery and checkpoint preflight.

This tool intentionally never starts a job or reads model tensor data.  It uses
only fixed, allow-listed Slurm/accounting commands and performs shallow checks
of paths supplied explicitly by the caller.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import socket
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

COMMAND_TIMEOUT_SECONDS = 30.0
MAX_COMMAND_OUTPUT = 16_384
SAFE_IDENTITY = re.compile(r"^[A-Za-z0-9_.@+-]+$")


def _truncate(value: str, limit: int = MAX_COMMAND_OUTPUT) -> str:
    """Bound command output so a malformed site response cannot fill the report."""
    if len(value) <= limit:
        return value
    return value[:limit] + f"\n...[truncated at {limit} characters]"


def run_command(argv: Sequence[str], timeout: float = COMMAND_TIMEOUT_SECONDS) -> dict[str, Any]:
    """Run one fixed, non-interactive diagnostic command.

    No shell is used and the command list is checked for job-launching verbs as a
    defense-in-depth measure.  This module has no path that invokes a scheduler.
    """
    if not argv:
        raise ValueError("diagnostic command cannot be empty")
    command = tuple(str(part) for part in argv)
    forbidden = {"srun", "sbatch", "salloc"}
    if Path(command[0]).name in forbidden:
        raise ValueError(f"refusing job-launching diagnostic: {command[0]}")
    started = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as error:
        return {
            "argv": list(command),
            "available": False,
            "returncode": None,
            "stdout": "",
            "stderr": str(error),
            "timed_out": False,
            "duration_seconds": round(time.monotonic() - started, 3),
        }
    except subprocess.TimeoutExpired as error:
        stdout = error.stdout or ""
        stderr = error.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        return {
            "argv": list(command),
            "available": True,
            "returncode": None,
            "stdout": _truncate(stdout),
            "stderr": _truncate(stderr or "command timed out"),
            "timed_out": True,
            "duration_seconds": round(time.monotonic() - started, 3),
        }
    return {
        "argv": list(command),
        "available": True,
        "returncode": completed.returncode,
        "stdout": _truncate(completed.stdout),
        "stderr": _truncate(completed.stderr),
        "timed_out": False,
        "duration_seconds": round(time.monotonic() - started, 3),
    }


def _identity() -> dict[str, Any]:
    username_result = run_command(("id", "-un"))
    groups_result = run_command(("id", "-Gn"))
    username = username_result["stdout"].strip()
    if username and not SAFE_IDENTITY.fullmatch(username):
        username = ""
    groups = groups_result["stdout"].strip().split()
    groups = [group for group in groups if SAFE_IDENTITY.fullmatch(group)]
    return {
        "username": username or None,
        "groups": groups,
        "id_username_command": username_result,
        "id_groups_command": groups_result,
    }


def _environment_paths() -> dict[str, Any]:
    """Expose only the two CSCS paths needed by the workflow."""
    values: dict[str, Any] = {}
    for name in ("HOME", "SCRATCH"):
        raw = os.environ.get(name)
        item: dict[str, Any] = {"set": bool(raw)}
        if raw:
            path = Path(raw).expanduser()
            item.update(
                path=str(path),
                exists=path.exists(),
                is_dir=path.is_dir(),
                readable=os.access(path, os.R_OK),
                writable=os.access(path, os.W_OK),
            )
        values[name] = item
    return values


def _safe_metadata(config: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "model_type",
        "architectures",
        "dtype",
        "torch_dtype",
        "num_hidden_layers",
        "hidden_size",
        "num_attention_heads",
        "num_key_value_heads",
        "num_local_experts",
        "num_experts",
        "n_routed_experts",
        "n_shared_experts",
        "moe_latent_size",
        "vocab_size",
        "max_position_embeddings",
    )
    result: dict[str, Any] = {}
    for key in keys:
        value = config.get(key)
        if isinstance(value, (str, int, float, bool)) or (
            isinstance(value, list)
            and all(isinstance(item, (str, int, float, bool)) for item in value)
        ):
            result[key] = value
    return result


def _inside(root: Path, candidate: Path) -> bool:
    try:
        candidate.relative_to(root)
    except ValueError:
        return False
    return True


def inspect_hf_checkpoint(checkpoint: Path) -> dict[str, Any]:
    """Inspect HF JSON metadata and shard sizes without opening tensor files."""
    root = checkpoint.expanduser().resolve()
    result: dict[str, Any] = {
        "path": str(root),
        "exists": root.exists(),
        "is_dir": root.is_dir(),
        "readable": os.access(root, os.R_OK),
        "config": {},
        "index": {},
        "issues": [],
    }
    if not root.is_dir():
        result["issues"].append("checkpoint_directory_missing")
        return result

    config_path = root / "config.json"
    config_info: dict[str, Any] = {
        "path": str(config_path),
        "exists": config_path.is_file(),
        "readable": os.access(config_path, os.R_OK),
    }
    if config_path.is_file() and config_info["readable"]:
        try:
            parsed = json.loads(config_path.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                raise TypeError("config JSON must be an object")
            config_info["metadata"] = _safe_metadata(parsed)
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
            config_info["error"] = str(error)
            result["issues"].append("config_json_invalid")
    elif not config_info["exists"]:
        result["issues"].append("config_json_missing")
    else:
        result["issues"].append("config_json_unreadable")
    result["config"] = config_info

    index_path = root / "model.safetensors.index.json"
    index_info: dict[str, Any] = {
        "path": str(index_path),
        "exists": index_path.is_file(),
        "readable": os.access(index_path, os.R_OK),
        "shard_count": 0,
        "weight_entry_count": 0,
        "shards": [],
        "logical_weight_bytes": 0,
        "all_shards_present": False,
    }
    if index_path.is_file() and index_info["readable"]:
        try:
            parsed_index = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = parsed_index.get("weight_map") if isinstance(parsed_index, dict) else None
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError("weight_map must be a non-empty object")
            shards = sorted({str(name) for name in weight_map.values()})
            index_info["weight_entry_count"] = len(weight_map)
            index_info["shard_count"] = len(shards)
            all_present = True
            logical_bytes = 0
            seen_resolved: set[Path] = set()
            for shard_name in shards:
                shard_path = (root / shard_name).resolve()
                shard_info: dict[str, Any] = {
                    "name": shard_name,
                    "path": str(shard_path),
                    "inside_checkpoint": _inside(root, shard_path),
                    "exists": False,
                    "readable": False,
                    "logical_bytes": 0,
                }
                if not shard_info["inside_checkpoint"]:
                    all_present = False
                    result["issues"].append("index_shard_outside_checkpoint")
                elif shard_path.is_file():
                    shard_info["exists"] = True
                    shard_info["readable"] = os.access(shard_path, os.R_OK)
                    if shard_info["readable"]:
                        shard_info["logical_bytes"] = shard_path.stat().st_size
                        if shard_path not in seen_resolved:
                            logical_bytes += shard_info["logical_bytes"]
                            seen_resolved.add(shard_path)
                    else:
                        all_present = False
                        result["issues"].append("index_shard_unreadable")
                else:
                    all_present = False
                    result["issues"].append("index_shard_missing")
                index_info["shards"].append(shard_info)
            index_info["logical_weight_bytes"] = logical_bytes
            index_info["all_shards_present"] = all_present
            if not all_present:
                result["issues"].append("index_shard_set_incomplete")
        except (OSError, ValueError, json.JSONDecodeError) as error:
            index_info["error"] = str(error)
            result["issues"].append("safetensors_index_invalid")
    elif not index_info["exists"]:
        result["issues"].append("safetensors_index_missing")
    else:
        result["issues"].append("safetensors_index_unreadable")
    result["index"] = index_info
    result["ok"] = not result["issues"]
    return result


def inspect_path(label: str, raw_path: str | None, expected: str) -> dict[str, Any] | None:
    if raw_path is None:
        return None
    path = Path(raw_path).expanduser().resolve()
    item: dict[str, Any] = {
        "label": label,
        "input": raw_path,
        "path": str(path),
        "exists": path.exists(),
        "is_file": path.is_file(),
        "is_dir": path.is_dir(),
        "readable": os.access(path, os.R_OK),
        "writable": os.access(path, os.W_OK),
        "expected": expected,
    }
    item["ok"] = (
        item["exists"]
        and item["readable"]
        and ((expected == "file" and item["is_file"]) or (expected == "directory" and item["is_dir"]))
    )
    if expected == "file" and item["is_file"]:
        item["bytes"] = path.stat().st_size
    if not item["ok"]:
        item["issue"] = f"{expected}_missing_or_unreadable"
    return item


def inspect_native_root(native_root: Path) -> dict[str, Any]:
    item = inspect_path("native_root", str(native_root), "directory")
    assert item is not None
    if not item["ok"]:
        return item
    root = native_root.expanduser().resolve()
    iterations = sorted(
        child.name for child in root.iterdir() if child.is_dir() and re.fullmatch(r"iter_\d+", child.name)
    )
    item["direct_iteration_count"] = len(iterations)
    item["direct_iterations"] = iterations
    tracker = root / "latest_checkpointed_iteration.txt"
    item["latest_tracker"] = {
        "path": str(tracker),
        "exists": tracker.is_file(),
        "readable": os.access(tracker, os.R_OK),
    }
    if tracker.is_file() and os.access(tracker, os.R_OK):
        item["latest_tracker"]["value"] = tracker.read_text(encoding="utf-8", errors="replace").strip()[:128]
    item["ok"] = bool(iterations) or item["latest_tracker"]["exists"]
    if not item["ok"]:
        item["issue"] = "no_direct_iteration_or_latest_tracker"
    return item


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    identity = _identity()
    username = identity["username"]
    account_query = (
        f"user={username}" if username and SAFE_IDENTITY.fullmatch(username) else "user=UNKNOWN"
    )
    commands = {
        "slurm_associations": run_command(
            ("sacctmgr", "-nP", "show", "assoc", "where", account_query,
             "format=Cluster,Account,Partition,QOS,DefaultQOS")
        ),
        "partitions": run_command(("sinfo", "--noheader", "--format=%P|%a|%l|%D|%G")),
        "debug_partition": run_command(("scontrol", "show", "partition=debug")),
        "quota": run_command(("quota",)),
    }
    report: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "host": {"hostname": socket.gethostname(), "platform": platform.platform()},
        "identity": identity,
        "environment": _environment_paths(),
        "slurm": {"commands": commands, "command_timeout_seconds": COMMAND_TIMEOUT_SECONDS},
        "paths": {},
    }
    if args.project_store:
        report["paths"]["project_store"] = inspect_path("project_store", args.project_store, "directory")
    if args.edf:
        report["paths"]["edf"] = inspect_path("edf", args.edf, "file")
    if args.hf_checkpoint:
        report["paths"]["hf_checkpoint"] = inspect_hf_checkpoint(Path(args.hf_checkpoint))
    if args.native_root:
        report["paths"]["native_root"] = inspect_native_root(Path(args.native_root))
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write JSON to a new file; refuse to overwrite")
    parser.add_argument("--project-store", help="Explicit project-store directory to inspect")
    parser.add_argument("--hf-checkpoint", help="HF checkpoint directory; inspect JSON/index only")
    parser.add_argument("--native-root", help="Native checkpoint root; inspect direct iter_* entries only")
    parser.add_argument("--edf", help="Container EDF file to inspect for readability")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = build_report(args)
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        try:
            with args.output.expanduser().open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(payload)
        except (OSError, FileExistsError) as error:
            print(f"cannot create report {args.output}: {error}", file=sys.stderr)
            return 2
    else:
        sys.stdout.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
