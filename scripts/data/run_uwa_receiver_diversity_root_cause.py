#!/usr/bin/env python3
"""Run the development-only UWA receiver-diversity root-cause matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from autorole.data.uwa_receiver_diversity_experiment import load_config, run_experiment
from autorole.data.uwa_underground_farm import load_joint_source
from autorole.data.uwa_underground_farm_source import DEFAULT_DATA_ROOT, verify_development


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/tasks/uwa_receiver_diversity_root_cause.yaml"


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, text=True, capture_output=True,
    ).stdout.strip()


def _publish(path: Path, payload: dict) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.part")
    try:
        with temporary.open("x", encoding="utf-8") as sink:
            json.dump(payload, sink, indent=2, sort_keys=True, allow_nan=False)
            sink.write("\n")
        os.chmod(temporary, 0o600)
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actual", action="store_true")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    args = parser.parse_args(argv)
    config_path = args.config.resolve()
    config_raw = config_path.read_bytes()
    config = load_config(config_path)
    output = ROOT / str(config["output_json"])
    if not args.actual:
        print(json.dumps({
            "ready": True, "actual": False, "opens_source": False, "writes_output": False,
            "development_only": True, "output": str(output),
        }, sort_keys=True))
        return 0
    launch_status = _git("status", "--porcelain=v1", "--untracked-files=all")
    if launch_status:
        raise RuntimeError("actual UWA receiver experiment requires a clean worktree")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    verify_development(args.data_root)
    result = run_experiment(load_joint_source(args.data_root / "_downloads"), config)
    if _git("status", "--porcelain=v1", "--untracked-files=all") != launch_status:
        raise RuntimeError("repository changed during UWA receiver experiment")
    payload = {
        **result,
        "config": str(config_path.relative_to(ROOT)),
        "config_sha256": hashlib.sha256(config_raw).hexdigest(),
        "command": [str(Path(sys.argv[0]).resolve().relative_to(ROOT)), *sys.argv[1:]],
        "provenance": {"commit": _git("rev-parse", "HEAD"), "git_clean": True},
    }
    _publish(output, payload)
    print(json.dumps({
        "actual": True, "decision": payload["decision"], "output": str(output),
        "selected_period": payload["mechanism_selection"]["selected_period"],
        "selected_window": payload["mechanism_selection"]["selected_window"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
