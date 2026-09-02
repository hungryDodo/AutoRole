#!/usr/bin/env python3
"""Run the bounded consumed FlockLab rotating-measurement opportunity audit."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/tasks/flocklab_rotating_measurement_opportunity.yaml"


def _repository_state() -> tuple[str, tuple[str, ...]]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = tuple(subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=ROOT, text=True,
    ).splitlines())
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
from autorole.data.p1r_flocklab_persistent_probe import load_persistent_probe_config  # noqa: E402
from autorole.data.p1r_flocklab_rotating_opportunity import (  # noqa: E402
    load_rotating_opportunity_config,
    run_rotating_opportunity_audit,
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
        raise RuntimeError("rotating-opportunity actual requires a clean launch tree")
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before rotating-opportunity source access")
    config = load_rotating_opportunity_config(config_path)
    base = load_persistent_probe_config(ROOT / config.base_config_path)
    ids = JULY_OCTOBER_COMMON_NODE_IDS
    july = load_flocklab_sky_trace(
        data_root, JULY_SPEC, ids, expected_retained_tests=223
    )
    traces = {
        "2019-10": load_flocklab_sky_trace(
            data_root, OCTOBER_SPEC, ids, expected_retained_tests=130
        ),
        "2019-11": load_flocklab_sky_trace(
            data_root, NOVEMBER_SPEC, ids, expected_retained_tests=108
        ),
        "2019-12": load_flocklab_sky_trace(
            data_root, DECEMBER_SPEC, ids, expected_retained_tests=100
        ),
    }
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before rotating-opportunity compute")
    result = run_rotating_opportunity_audit(july, traces, base, config)
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed during rotating-opportunity compute")
    payload = {
        **result,
        "provenance": {
            "git_head": head,
            "git_status_short": list(status),
            "repository_state_verified_before_and_after": True,
            "config_path": str(config_path.relative_to(ROOT)),
            "config_file_sha256": _sha256(config_path),
            "retained_reference_path": config.retained_reference_path,
            "retained_reference_sha256": _sha256(ROOT / config.retained_reference_path),
            "numerical_threads": 1,
            "fresh_data": False,
            "hardware": False,
        },
    }
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("x", encoding="utf-8") as stream:
        stream.write(serialized)
    return {"decision": result["decision"], "output": str(output_json), "sha256": _sha256(output_json)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config_path = args.config.resolve()
    config = load_rotating_opportunity_config(config_path)
    configured_output = (ROOT / config.output_json).resolve()
    if args.output_json is not None and args.output_json.resolve() != configured_output:
        parser.error("output JSON must match the configured retained path")
    if args.dry_run:
        print(json.dumps({
            "ready": True,
            "task_id": config.task_id,
            "schedule_estimator_candidates": 126 * 2 * 7,
            "selection_month": config.selection_month[0],
            "diagnostic_validation_month": config.validation_month[0],
            "probe_packets_per_test": config.probes_per_test,
            "fixed_total_link_transmissions": config.total_transmissions,
            "fresh_data": False,
            "writes_output": False,
            "learner": False,
            "hardware": False,
        }, sort_keys=True))
        return 0
    if configured_output.exists() or configured_output.is_symlink():
        parser.error("configured retained output already exists")
    data_root = resolve_data_root(args.data_root)
    print(json.dumps(run(config_path, data_root, configured_output), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
