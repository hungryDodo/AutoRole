#!/usr/bin/env python3
"""Run the shared-geometry causal-field v2 benchmark matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def _git_commit() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=False, capture_output=True, text=True
    )
    return completed.stdout.strip() if completed.returncode == 0 else "unavailable"


def _worktree_status() -> str:
    completed = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError("unable to inspect the Git worktree")
    return completed.stdout


def _repository_state() -> tuple[str, str]:
    before = _git_commit()
    status = _worktree_status()
    after = _git_commit()
    if before == "unavailable" or before != after:
        raise RuntimeError("repository HEAD changed while its state was being captured")
    return before, status


# Capture provenance before importing project code. A retained run must execute and publish
# against this exact state; main() checks it again before computation and before output.
LAUNCH_REPOSITORY_STATE = _repository_state()


from autorole.sim.causal_field_benchmark import BASELINE_POLICIES  # noqa: E402
from autorole.sim.physical_causal_field import (  # noqa: E402
    PhysicalCausalFieldConfig,
    run_physical_causal_field_benchmark,
)
from autorole.sim.physical_world import (  # noqa: E402
    PhysicalFieldSpec,
    PhysicalWorld,
    PhysicalWorldSpec,
    RadioGraphSpec,
)


HOPS = ("0", "1", "2", "3", "adaptive")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", nargs="+", type=int, default=[5, 10, 20])
    parser.add_argument("--hops", nargs="+", choices=HOPS, default=list(HOPS))
    parser.add_argument("--policies", nargs="+", choices=BASELINE_POLICIES,
                        default=list(BASELINE_POLICIES))
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--task-seed", type=int, default=20260825)
    parser.add_argument("--layout-seed", type=int, default=20260826)
    parser.add_argument("--radio-seed", type=int, default=20260827)
    parser.add_argument("--transport-seed", type=int, default=20260828)
    parser.add_argument("--extent-m", nargs=2, type=float, default=[100.0, 100.0])
    parser.add_argument("--sensing-neighbors", type=int, default=4)
    parser.add_argument(
        "--radio-graph-kind",
        choices=("geometric_radius", "geometric_radius_shadowed"),
        default="geometric_radius",
    )
    parser.add_argument("--radio-max-range-m", type=float, default=60.0)
    parser.add_argument("--radio-link-retention-probability", type=float, default=0.85)
    parser.add_argument("--report-budget", type=int, default=2)
    parser.add_argument("--payload-bytes", type=int, default=4)
    parser.add_argument("--drop-probability", type=float, default=0.08)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--bitrate-bps", type=int, default=1_000_000)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--engineering-smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _horizon(value: str) -> int | str:
    return value if value == "adaptive" else int(value)


def _config(args, node_count: int, horizon: int | str) -> PhysicalCausalFieldConfig:
    return PhysicalCausalFieldConfig(
        node_count=node_count,
        steps=args.steps,
        horizon=horizon,
        task_seed=args.task_seed,
        layout_seed=args.layout_seed,
        radio_seed=args.radio_seed,
        transport_seed=args.transport_seed,
        radio_graph_kind=args.radio_graph_kind,
        radio_max_range_m=args.radio_max_range_m,
        radio_link_retention_probability=args.radio_link_retention_probability,
        extent_m=tuple(args.extent_m),
        sensing_neighbors=args.sensing_neighbors,
        report_budget=args.report_budget,
        payload_bytes=args.payload_bytes,
        drop_probability=args.drop_probability,
        max_retries=args.max_retries,
        bitrate_bps=args.bitrate_bps,
    )


def _readiness(args) -> list[dict[str, object]]:
    rows = []
    previous_world = None
    previous_field = None
    for nodes in args.nodes:
        world = PhysicalWorld.generate(PhysicalWorldSpec(
            node_count=nodes,
            layout_seed=args.layout_seed,
            extent_m=tuple(args.extent_m),
            sensing_neighbors=args.sensing_neighbors,
        ))
        field = world.field_trajectory(PhysicalFieldSpec(
            steps=args.steps, task_seed=args.task_seed
        ))
        graph = world.radio_graph(RadioGraphSpec(
            kind=args.radio_graph_kind,
            seed=args.radio_seed,
            max_range_m=args.radio_max_range_m,
            link_retention_probability=args.radio_link_retention_probability,
        ))
        if previous_world is not None:
            common = previous_world.spec.node_count
            if not (
                (world.positions_m[:common] == previous_world.positions_m).all()
                and (field.values_q7[:, :common] == previous_field.values_q7).all()
            ):
                raise AssertionError("cross-N position or complete-field prefix changed")
        rows.append({
            "node_count": nodes,
            "coordinate_sha256": world.coordinate_sha256,
            "field_sha256": field.field_sha256,
            "radio_graph_sha256": graph.graph_sha256,
            "radio_directed_links": len(graph.directed_link_distances_m),
            "cross_n_prefix_verified": previous_world is not None,
        })
        previous_world, previous_field = world, field
    return rows


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    if len(args.nodes) != len(set(args.nodes)) or any(node < 2 for node in args.nodes):
        parser.error("--nodes must contain unique integers >= 2")
    if args.nodes != sorted(args.nodes):
        parser.error("--nodes must be strictly increasing for prefix validation")
    if args.sensing_neighbors < 1 or args.sensing_neighbors >= min(args.nodes):
        parser.error("--sensing-neighbors must be in [1, min(nodes))")
    if len(args.hops) != len(set(args.hops)) or len(args.policies) != len(set(args.policies)):
        parser.error("--hops and --policies must not contain duplicates")
    matrix = [
        {"node_count": node_count, "horizon": _horizon(hops)}
        for node_count in args.nodes for hops in args.hops
    ]
    start_commit = start_status = None
    dirty = False
    if not args.dry_run:
        if args.output_json is None:
            parser.error("--output-json is required unless --dry-run is used")
        if args.output_json.exists() or args.output_json.is_symlink():
            parser.error("refusing to overwrite existing --output-json")
        start_commit, start_status = LAUNCH_REPOSITORY_STATE
        if _repository_state() != LAUNCH_REPOSITORY_STATE:
            parser.error("repository state changed before the run; refusing to execute")
        dirty = bool(start_status.strip())
        if dirty and not args.engineering_smoke:
            parser.error(
                "retained runs require a clean worktree; use --engineering-smoke for tests"
            )
    readiness = _readiness(args)
    if args.dry_run:
        print(json.dumps({
            "schema": "autorole.physical-causal-field.plan.v2",
            "dry_run": True,
            "matrix": matrix,
            "policies": args.policies,
            "readiness": readiness,
            "scientific_run": False,
        }, sort_keys=True, allow_nan=False))
        return
    assert args.output_json is not None and start_commit is not None and start_status is not None
    runs = [
        run_physical_causal_field_benchmark(
            _config(args, cell["node_count"], cell["horizon"]), policies=args.policies
        )
        for cell in matrix
    ]
    if _repository_state() != (start_commit, start_status):
        parser.error("repository state changed during the run; refusing to publish output")
    document = {
        "schema": "autorole.physical-causal-field.exploration-matrix.v2",
        "commit": start_commit,
        "worktree_dirty": dirty,
        "worktree_status_sha256": hashlib.sha256(start_status.encode()).hexdigest(),
        "repository_state_verified_unchanged": True,
        "execution_scope": (
            "engineering_smoke_not_scientific_evidence"
            if args.engineering_smoke else "retained_exploration"
        ),
        "command": " ".join(shlex.quote(value) for value in sys.argv),
        "readiness": readiness,
        "runs": runs,
    }
    encoded = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(args.output_json, flags, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(encoded)
    print(json.dumps({
        "schema": document["schema"],
        "runs": len(runs),
        "output_json": str(args.output_json),
    }, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
