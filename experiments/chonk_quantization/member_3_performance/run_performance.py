"""Safe Member 3 performance entry point scaffold.

This module deliberately performs no file writes, GPU work, network calls, or
SLURM operations. Implement it only after the artifact, loader, and performance
contracts have been reviewed; then delegate to the shared benchmarking workflow.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def run_performance(
    artifact_manifest: Path,
    loader_profile: Path,
    performance_config: Path,
    output_dir: Path,
) -> Path:
    """Run the shared benchmark and return its result path.

    The implementation must call the existing plan/orchestrate/summarize modules
    rather than creating a second benchmark client. Until the loader and runtime
    adapter pass review, failing explicitly is safer than silently ignoring an
    input or launching an untracked job.
    """
    del artifact_manifest, loader_profile, performance_config, output_dir
    raise NotImplementedError(
        "Member 3 performance scaffold is not implemented. Validate the artifact "
        "and loader profile, then connect this entry point to the shared "
        "benchmarking/plan.py and benchmarking/orchestrate.py workflow; no job "
        "was submitted and no output was written."
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Member 3 performance scaffold; safe until the shared adapter is implemented."
    )
    parser.add_argument("--artifact-manifest", type=Path, required=True)
    parser.add_argument("--loader-profile", type=Path, required=True)
    parser.add_argument("--performance-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        run_performance(
            args.artifact_manifest,
            args.loader_profile,
            args.performance_config,
            args.output_dir,
        )
    except NotImplementedError as error:
        parser.exit(2, f"Incomplete performance template: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
