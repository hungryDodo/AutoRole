#!/usr/bin/env python3
"""Run the bounded consumed native packet burst-feedback ceiling."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/tasks/flocklab_native_burst_feedback_ceiling.yaml"


def _repository_state() -> tuple[str, tuple[str, ...]]:
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
    ).strip()
    status = tuple(subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=ROOT, text=True,
    ).splitlines())
    return head, status


LAUNCH_STATE = _repository_state()

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from autorole.data.flocklab_packet_trace import load_flocklab_packet_trace  # noqa: E402
from autorole.data.flocklab_sky_trace import (  # noqa: E402
    DECEMBER_SPEC,
    JULY_OCTOBER_COMMON_NODE_IDS,
    JULY_SPEC,
    NOVEMBER_SPEC,
    OCTOBER_SPEC,
    load_flocklab_sky_trace,
)
from autorole.data.p1r_flocklab_adaptive_receivers_config import (  # noqa: E402
    load_adaptive_receiver_config,
)
from autorole.data.p1r_flocklab_burst_feedback import (  # noqa: E402
    run_burst_feedback_ceiling,
)
from autorole.data.p1r_flocklab_burst_feedback_config import (  # noqa: E402
    load_burst_feedback_config,
)
from autorole.data.p1r_flocklab_opportunistic_config import (  # noqa: E402
    load_opportunistic_pilot_config,
)
from autorole.data.p1r_flocklab_packet_semantics_config import (  # noqa: E402
    load_packet_semantics_config,
)
from autorole.data.p1r_flocklab_persistent_probe import (  # noqa: E402
    load_persistent_probe_config,
)
from autorole.data.paths import resolve_data_root  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(config_path: Path, data_root: Path, output_json: Path) -> dict[str, object]:
    head, status = LAUNCH_STATE
    if status:
        raise RuntimeError("burst-feedback actual requires a clean launch tree")
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository changed before burst-feedback source access")
    config = load_burst_feedback_config(config_path)
    adaptive_path = ROOT / config.base_config_path
    adaptive = load_adaptive_receiver_config(adaptive_path)
    opportunistic_path = ROOT / adaptive.base_config_path
    opportunistic = load_opportunistic_pilot_config(opportunistic_path)
    packet_path = ROOT / opportunistic.base_config_path
    packet = load_packet_semantics_config(packet_path)
    base_path = ROOT / packet.base_config_path
    base = load_persistent_probe_config(base_path)
    paths = (config_path, adaptive_path, opportunistic_path, packet_path, base_path)
    hashes = tuple(_sha256(path) for path in paths)
    ids = JULY_OCTOBER_COMMON_NODE_IDS
    july = load_flocklab_sky_trace(
        data_root, JULY_SPEC, ids, expected_retained_tests=223,
    )
    specs = {
        "2019-10": OCTOBER_SPEC,
        "2019-11": NOVEMBER_SPEC,
        "2019-12": DECEMBER_SPEC,
    }
    counts = dict(config.retained_tests)
    aggregates = {
        month: load_flocklab_sky_trace(
            data_root, spec, ids, expected_retained_tests=counts[month],
        )
        for month, spec in specs.items()
    }
    packets = {
        month: load_flocklab_packet_trace(data_root, specs[month], aggregates[month])
        for month in specs
    }
    if _repository_state() != LAUNCH_STATE or hashes != tuple(
        _sha256(path) for path in paths
    ):
        raise RuntimeError("repository or config changed before burst-feedback compute")
    result = run_burst_feedback_ceiling(
        july, aggregates, packets, base, opportunistic, adaptive, config,
    )
    if _repository_state() != LAUNCH_STATE or hashes != tuple(
        _sha256(path) for path in paths
    ):
        raise RuntimeError("repository or config changed during burst-feedback compute")
    payload = {
        **result,
        "provenance": {
            "git_head": head,
            "git_status_short": list(status),
            "repository_and_configs_verified_before_and_after": True,
            "config_chain": [
                {"path": str(path.relative_to(ROOT)), "sha256": digest}
                for path, digest in zip(paths, hashes)
            ],
            "archive_sha256": {
                month: spec.archive_sha256 for month, spec in specs.items()
            },
            "numerical_threads": 1,
            "fresh_data": False,
            "hardware": False,
        },
    }
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("x", encoding="utf-8") as stream:
        stream.write(serialized)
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
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--actual", action="store_true")
    args = parser.parse_args(argv)
    config_path = args.config.resolve()
    config = load_burst_feedback_config(config_path)
    configured_output = (ROOT / config.output_json).resolve()
    if args.output_json is not None and args.output_json.resolve() != configured_output:
        parser.error("output JSON must match the configured retained path")
    if args.dry_run:
        print(json.dumps({
            "ready": True,
            "task_id": config.task_id,
            "backup_budget": config.budget,
            "ack_leases": list(config.leases),
            "ack_budget_modes": list(config.budget_modes),
            "consumed_exploratory": True,
            "fresh_data": False,
            "writes_output": False,
            "learner": False,
            "simulator": False,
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
