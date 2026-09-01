#!/usr/bin/env python3
"""Run the consumed-month reset KL-UCB FlockLab pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/tasks/flocklab_reset_kl_ucb_consumed_pilot.yaml"


def _repository_state() -> tuple[str, tuple[str, ...]]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = tuple(subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=ROOT,
        text=True,
    ).splitlines())
    return head, status


LAUNCH_STATE = _repository_state()

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from autorole.data.flocklab_sky_trace import (  # noqa: E402
    JULY_OCTOBER_COMMON_NODE_IDS,
    JULY_SPEC,
    NOVEMBER_SPEC,
    OCTOBER_SPEC,
    load_flocklab_sky_trace,
)
from autorole.data.p1r_flocklab_online_feedback import (  # noqa: E402
    load_online_feedback_config,
    run_consumed_month_pilot,
)
from autorole.data.paths import resolve_data_root  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(config_path: Path, data_root: Path, output_json: Path) -> dict[str, object]:
    launch_head, launch_status = LAUNCH_STATE
    if launch_status:
        raise RuntimeError(f"FlockLab KL-UCB actual requires a clean launch tree: {launch_status}")
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before FlockLab KL-UCB source access")
    config = load_online_feedback_config(config_path)
    july = load_flocklab_sky_trace(
        data_root, JULY_SPEC, JULY_OCTOBER_COMMON_NODE_IDS, expected_retained_tests=223
    )
    october = load_flocklab_sky_trace(
        data_root, OCTOBER_SPEC, JULY_OCTOBER_COMMON_NODE_IDS, expected_retained_tests=130
    )
    november = load_flocklab_sky_trace(
        data_root, NOVEMBER_SPEC, JULY_OCTOBER_COMMON_NODE_IDS, expected_retained_tests=108
    )
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before FlockLab KL-UCB compute")
    result = run_consumed_month_pilot(
        july, {"2019-10": october, "2019-11": november}, config
    )
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed during FlockLab KL-UCB compute")
    payload = {
        **result,
        "provenance": {
            "git_head": launch_head,
            "git_status_short": list(launch_status),
            "repository_state_verified_before_and_after": True,
            "config_path": str(config_path.relative_to(ROOT)),
            "config_file_sha256": _sha256(config_path),
            "training": False,
            "hardware": False,
        },
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return {
        "decision": result["decision"],
        "output": str(output_json),
        "sha256": _sha256(output_json),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config = load_online_feedback_config(args.config)
    if args.dry_run:
        print(json.dumps({
            "ready": True,
            "consumed_months": dict(config.evaluation_months),
            "policy": config.policy_name,
            "confirmation_evidence": False,
            "december_or_later_opened": False,
            "writes_output": False,
            "training": False,
            "hardware": False,
        }, sort_keys=True))
        return 0
    if args.output_json is None:
        parser.error("--output-json is required without --dry-run")
    if args.output_json.exists() or args.output_json.is_symlink():
        parser.error("output JSON already exists")
    print(json.dumps(
        run(args.config.resolve(), resolve_data_root(args.data_root), args.output_json),
        sort_keys=True,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
