#!/usr/bin/env python3
"""Run the bounded BattLeDIM matched-false-alarm detection audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/tasks/battledim_matched_detection_pilot.yaml"


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _repository_state() -> tuple[str, tuple[str, ...]]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = tuple(
        subprocess.check_output(
            ["git", "status", "--short", "--untracked-files=all"], cwd=ROOT, text=True
        ).splitlines()
    )
    return head, status


def _exclusive_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _command_argv() -> list[str]:
    script = Path(sys.argv[0])
    if script.is_absolute():
        script = script.relative_to(ROOT)
    return [str(script), *sys.argv[1:]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    launch_head, launch_status = _repository_state()
    sys.path.insert(0, str(ROOT / "src"))
    from autorole.data.battledim import load_battledim_dataset
    from autorole.data.battledim_matched_detection import (
        load_matched_detection_config_text,
        run_matched_detection_pilot,
    )

    config_bytes = args.config.read_bytes()
    config_sha256 = _sha256_bytes(config_bytes)
    config = load_matched_detection_config_text(config_bytes.decode("utf-8"))
    if args.dry_run:
        print(
            json.dumps(
                {
                    "ready": True,
                    "schema": config["schema"],
                    "fit_events": config["split"]["fit_events"],
                    "validation_events": config["split"]["validation_events"],
                    "evaluation_2019_opened": False,
                    "writes_output": False,
                    "training": False,
                    "hardware": False,
                },
                sort_keys=True,
            )
        )
        return 0
    if launch_status:
        parser.error("matched-detection audit requires a clean worktree")
    if _repository_state() != (launch_head, launch_status):
        parser.error("repository changed before matched-detection audit")
    result = run_matched_detection_pilot(load_battledim_dataset(args.data_root), config)
    if (
        _repository_state() != (launch_head, launch_status)
        or args.config.read_bytes() != config_bytes
    ):
        parser.error("repository or config changed during matched-detection audit")
    result["provenance"] = {
        "git_head": launch_head,
        "git_status_short": list(launch_status),
        "config_path": str(args.config.relative_to(ROOT)),
        "config_sha256": config_sha256,
        "command": _command_argv(),
    }
    output = ROOT / str(config["output_json"])
    _exclusive_json(output, result)
    print(
        json.dumps(
            {
                "output": str(output),
                "decision": result["gate"]["decision"],
                "evaluation_2019_opened": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
