#!/usr/bin/env python3
"""Run the bounded selected-feedback FlockLab fixed-share mode pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/tasks/flocklab_exp3s_probe_passive_mode_consumed.yaml"
DEFAULT_OUTPUT = ROOT / "outputs/p1r_flocklab/flocklab_exp3s_probe_passive_mode_consumed_v1.json"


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

from autorole.data.flocklab_sky_trace import (  # noqa: E402
    DECEMBER_SPEC,
    JULY_OCTOBER_COMMON_NODE_IDS,
    JULY_SPEC,
    NOVEMBER_SPEC,
    OCTOBER_SPEC,
    load_flocklab_sky_trace,
)
from autorole.data.p1r_flocklab_exp3s_mode import (  # noqa: E402
    load_configs,
    run_exp3s_mode_pilot,
)
from autorole.data.paths import resolve_data_root  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(config_path: Path, data_root: Path, output_json: Path) -> dict[str, object]:
    head, status = LAUNCH_STATE
    if status:
        raise RuntimeError("fixed-share actual requires a clean launch tree")
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before fixed-share source access")
    config_bytes = config_path.read_bytes()
    config, base = load_configs(config_path, ROOT)
    july = load_flocklab_sky_trace(
        data_root, JULY_SPEC, JULY_OCTOBER_COMMON_NODE_IDS, expected_retained_tests=223
    )
    traces = {
        "2019-10": load_flocklab_sky_trace(
            data_root, OCTOBER_SPEC, JULY_OCTOBER_COMMON_NODE_IDS,
            expected_retained_tests=130,
        ),
        "2019-11": load_flocklab_sky_trace(
            data_root, NOVEMBER_SPEC, JULY_OCTOBER_COMMON_NODE_IDS,
            expected_retained_tests=108,
        ),
        "2019-12": load_flocklab_sky_trace(
            data_root, DECEMBER_SPEC, JULY_OCTOBER_COMMON_NODE_IDS,
            expected_retained_tests=100,
        ),
    }
    if _repository_state() != LAUNCH_STATE or config_path.read_bytes() != config_bytes:
        raise RuntimeError("repository or config changed before fixed-share compute")
    result = run_exp3s_mode_pilot(july, traces, base, config)
    if _repository_state() != LAUNCH_STATE or config_path.read_bytes() != config_bytes:
        raise RuntimeError("repository or config changed during fixed-share compute")
    payload = {
        **result,
        "provenance": {
            "git_head": head,
            "git_status_short": list(status),
            "repository_and_config_verified_before_and_after": True,
            "config_path": str(config_path.relative_to(ROOT)),
            "config_file_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "base_config_path": config.base_config_path,
            "base_config_file_sha256": _sha256(ROOT / config.base_config_path),
            "training": False,
            "hardware": False,
        },
    }
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("x", encoding="utf-8") as stream:
        stream.write(serialized)
    return {
        "decision": result["decision"],
        "selected_parameters": result["selected_parameters"],
        "output": str(output_json),
        "sha256": _sha256(output_json),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config, base = load_configs(args.config, ROOT)
    if args.dry_run:
        print(json.dumps({
            "ready": True,
            "task_id": config.task_id,
            "parameter_candidates": [
                {"name": row.name, "gamma": row.gamma, "alpha": row.alpha}
                for row in config.parameters
            ],
            "selection_data": "2019-07-tune-only",
            "consumed_months": dict(config.evaluation_months),
            "mode_seeds": list(config.seeds),
            "fixed_total_link_transmissions": base.total_transmissions,
            "counterfactual_mode_reward": False,
            "january_or_later_opened": False,
            "writes_output": False,
            "training": False,
            "hardware": False,
        }, sort_keys=True))
        return 0
    if args.output_json.exists() or args.output_json.is_symlink():
        parser.error("output JSON already exists")
    print(json.dumps(run(
        args.config.resolve(), resolve_data_root(args.data_root), args.output_json.resolve()
    ), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
