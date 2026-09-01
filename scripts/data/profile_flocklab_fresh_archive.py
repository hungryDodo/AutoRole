#!/usr/bin/env python3
"""Profile the frozen fresh FlockLab archive without evaluating a policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/tasks/flocklab_kl_ucb_plus_december_confirmation.yaml"


def _repository_state() -> tuple[str, tuple[str, ...]]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = tuple(
        subprocess.check_output(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=ROOT,
            text=True,
        ).splitlines()
    )
    return head, status


LAUNCH_STATE = _repository_state()

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from autorole.data.flocklab_fresh_source import (  # noqa: E402
    load_fresh_flocklab_config,
    profile_fresh_flocklab_structure,
)
from autorole.data.paths import resolve_data_root  # noqa: E402


def run(config_path: Path, data_root: Path) -> dict[str, object]:
    if LAUNCH_STATE[1]:
        raise RuntimeError("fresh FlockLab structure preflight requires a clean launch tree")
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before fresh FlockLab structure preflight")
    config = load_fresh_flocklab_config(config_path)
    archive = data_root / "flocklab_link_quality" / "_downloads" / config.archive_name
    profile = profile_fresh_flocklab_structure(archive, config)
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed during fresh FlockLab structure preflight")
    return {
        **profile,
        "provenance": {
            "git_head": LAUNCH_STATE[0],
            "git_status_short": list(LAUNCH_STATE[1]),
            "scientific_evaluation": False,
            "writes_output": False,
            "hardware": False,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config = load_fresh_flocklab_config(args.config)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "ready": True,
                    "archive": config.archive_name,
                    "official_md5": config.archive_md5,
                    "archive_bytes": config.archive_bytes,
                    "scientific_evaluation": False,
                    "opens_archive": False,
                    "writes_output": False,
                    "hardware": False,
                },
                sort_keys=True,
            )
        )
        return 0
    print(
        json.dumps(
            run(args.config.resolve(), resolve_data_root(args.data_root)),
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
