#!/usr/bin/env python3
"""Validate fleet/update manifests and print a host-only dry-run plan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.hardware.fleet_update import (  # noqa: E402
    build_rollout_plan,
    load_fleet_manifest,
    load_update_manifest,
)
from autorole.hardware.fleet_rollout_sim import (  # noqa: E402
    FailureInjection,
    SIMULATED_ACTIONS,
    simulate_fleet_rollout,
)


def _inputs(args: argparse.Namespace):
    fleet = load_fleet_manifest(args.fleet)
    update = load_update_manifest(args.update)
    return fleet, update, build_rollout_plan(fleet, update)


def _validate(args: argparse.Namespace) -> dict:
    fleet, update, plan = _inputs(args)
    return {
        "mode": "read_only_validation",
        "valid": True,
        "fleet_id": fleet.fleet_id,
        "fleet_node_count": len(fleet.nodes),
        "fleet_manifest_sha256": fleet.manifest_sha256,
        "update_id": update.update_id,
        "targeted_node_count": len(update.targets),
        "update_manifest_sha256": update.manifest_sha256,
        "plan_sha256": plan["plan_sha256"],
        "claim_scope": plan["claim_scope"],
        "ready_to_execute": plan["ready_to_execute"],
    }


def _plan(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict:
    if not args.dry_run:
        parser.error("plan requires --dry-run; this CLI has no update executor")
    return _inputs(args)[2]


def _simulate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict:
    if not args.dry_run:
        parser.error("simulate requires --dry-run; real transports remain disabled")
    if (args.fail_node is None) != (args.fail_action is None):
        parser.error("--fail-node and --fail-action must be supplied together")
    fleet, update, _ = _inputs(args)
    failure = (
        None
        if args.fail_node is None
        else FailureInjection(node_id=args.fail_node, action=args.fail_action)
    )
    return simulate_fleet_rollout(fleet, update, failure=failure)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only validation and planning for future fleet update transports"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("validate", "plan", "simulate"):
        child = subparsers.add_parser(command)
        child.add_argument("--fleet", type=Path, required=True)
        child.add_argument("--update", type=Path, required=True)
        if command in {"plan", "simulate"}:
            child.add_argument("--dry-run", action="store_true")
        if command == "simulate":
            child.add_argument("--fail-node")
            child.add_argument("--fail-action", choices=SIMULATED_ACTIONS)
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    try:
        if args.command == "validate":
            payload = _validate(args)
        elif args.command == "plan":
            payload = _plan(args, parser)
        else:
            payload = _simulate(args, parser)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
