#!/usr/bin/env python3
"""Reject data-independent own-age control when an offline schedule is equivalent."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/tasks/indoor_own_age_compileability_audit.yaml"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _action_hash(actions: np.ndarray) -> str:
    payload = json.dumps(actions.astype(bool).tolist(), separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def load_config() -> tuple[dict, bytes]:
    content = CONFIG.read_bytes()
    cfg = yaml.safe_load(content)
    required = {
        "schema": "autorole.indoor_own_age_compileability_audit.v1",
        "id": "indoor_own_age_compileability_audit_v1",
        "parent_arm": "quota_age",
        "expected_steps": 859,
        "expected_nodes": 13,
        "expected_channels": 2,
        "score": "own_age_only",
        "threshold": 4.0,
        "block_steps": 26,
        "quota": 6,
        "credit_period": 13,
        "credit_refill": 3,
        "credit_capacity": 123,
    }
    if any(cfg.get(key) != value for key, value in required.items()):
        raise ValueError("compileability audit design changed")
    panels = cfg.get("expected_panels")
    if not isinstance(panels, list) or len(panels) != len(set(panels)) or len(panels) != 4:
        raise ValueError("four unique retained panels required")
    return cfg, content


class _Mesh:
    def __init__(self, nodes: int, edges: object):
        self.node_count = nodes
        self._graph = np.zeros((nodes, nodes), dtype=bool)
        for edge in edges:
            if (not isinstance(edge, list) or len(edge) != 2
                    or any(type(node) is not int or not 0 <= node < nodes for node in edge)
                    or edge[0] == edge[1]):
                raise ValueError("invalid undirected edge")
            self._graph[edge[0], edge[1]] = self._graph[edge[1], edge[0]] = True

    def nodes_within_hops(self, node: int, hops: int) -> np.ndarray:
        if hops != 1:
            raise ValueError("audit uses one-hop graph only")
        return np.flatnonzero(self._graph[node])


def _age_policies(nodes: int, cfg: dict):
    from autorole.data.local_control_loop import QuotaSensingPolicy

    return [QuotaSensingPolicy(
        lambda view: float(view.own_age),
        threshold=cfg["threshold"],
        block_steps=cfg["block_steps"],
        quota=cfg["quota"],
    ) for _ in range(nodes)]


def _compiled_policies(actions: np.ndarray):
    from autorole.data.local_control_loop import LocalAction

    def make(node: int):
        def policy(view, sensing_available, reporting_available):
            selected = bool(actions[view.step, node])
            if selected and not (sensing_available and reporting_available):
                raise ValueError("compiled action exceeds credit")
            return LocalAction(selected, selected, view.step > 0)
        return policy

    return [make(node) for node in range(actions.shape[1])]


def sourcefree_equivalence(actions: np.ndarray, edges: object, cfg: dict) -> dict:
    """Compare own-age and compiled policies under two adversarial value tensors."""
    from autorole.data.local_control_loop import run_local_control

    schedule = np.asarray(actions)
    if schedule.ndim != 2 or schedule.dtype != bool or min(schedule.shape) < 1:
        raise ValueError("boolean [time,node] schedule required")
    steps, nodes = schedule.shape
    channels = int(cfg.get("expected_channels", 2))
    mesh = _Mesh(nodes, edges)
    common = dict(
        credit_period=cfg["credit_period"],
        credit_refill=cfg["credit_refill"],
        credit_capacity=cfg["credit_capacity"],
    )
    zero = np.zeros((steps, nodes, channels), dtype=np.float64)
    changed = np.random.default_rng(20260921).normal(1000., 250., zero.shape)
    age_zero = run_local_control(zero, _age_policies(nodes, cfg), mesh, **common)
    age_changed = run_local_control(changed, _age_policies(nodes, cfg), mesh, **common)
    compiled = run_local_control(changed, _compiled_policies(age_zero.sense), mesh, **common)
    fields = ("sense", "report", "listen", "receipt_edges")
    value_invariant = all(np.array_equal(getattr(age_zero, name), getattr(age_changed, name))
                          for name in fields)
    compiled_equivalent = all(np.array_equal(getattr(age_zero, name), getattr(compiled, name))
                              for name in fields)
    parent_equivalent = np.array_equal(age_zero.sense, schedule)
    costs = asdict(age_zero.costs)
    if (not value_invariant or not compiled_equivalent or not parent_equivalent
            or costs != asdict(age_changed.costs) or costs != asdict(compiled.costs)):
        raise ValueError("own-age trace is not exactly compileable")
    return {
        "value_perturbation_action_invariant": value_invariant,
        "compiled_trace_exact": compiled_equivalent,
        "parent_trace_exact": parent_equivalent,
        "action_hash": _action_hash(age_zero.sense),
        "costs": costs,
        "value_tensors": ["all_zero", "seeded_mean1000_std250"],
    }


def audit_parent(parent: dict, cfg: dict) -> dict:
    if (parent.get("schema") != "autorole.indoor_local_control_pilot.v1"
            or parent.get("result", {}).get("status") != "LOCAL_CONTROL_PILOT_COMPLETE"):
        raise ValueError("unexpected parent result")
    actions = []
    panel_rows = []
    for label in cfg["expected_panels"]:
        roster, phase = label.split("/", 1)
        try:
            arm = parent["result"]["rosters"][roster][phase]["arms"][cfg["parent_arm"]]
        except KeyError as error:
            raise ValueError(f"missing retained panel {label}") from error
        trace = np.asarray(arm["sensing_actions"])
        if trace.shape != (cfg["expected_steps"], cfg["expected_nodes"]) or trace.dtype != bool:
            raise ValueError(f"invalid action trace {label}")
        costs = arm["costs"]
        if costs["sense_count"] != int(trace.sum()) or costs["report_count"] != int(trace.sum()):
            raise ValueError(f"parent counts disagree in {label}")
        digest = _action_hash(trace)
        actions.append(trace)
        panel_rows.append({"panel": label, "action_hash": digest,
                           "sense_count": costs["sense_count"],
                           "report_count": costs["report_count"],
                           "action_switches": costs["action_switches"]})
    unique = sorted({_action_hash(trace) for trace in actions})
    equivalence = sourcefree_equivalence(actions[0], parent["result"]["geometry"]["undirected_edges"], cfg)
    all_parent_equal = all(np.array_equal(actions[0], trace) for trace in actions[1:])
    reject = bool(len(unique) == 1 and all_parent_equal
                  and equivalence["value_perturbation_action_invariant"]
                  and equivalence["compiled_trace_exact"]
                  and equivalence["parent_trace_exact"])
    return {
        "status": "REJECT_OWN_AGE_LEASE_AS_ONLINE_ADAPTATION" if reject else "REVIEW_COMPILEABILITY",
        "panel_count": len(panel_rows),
        "panels": panel_rows,
        "unique_action_hashes": unique,
        "all_retained_panels_exactly_equal": all_parent_equal,
        "sourcefree_equivalence": equivalence,
        "decision_inputs": ["public_step", "prior_own_action_age", "deterministic_credits",
                            "preprovided_graph_and_pair_timetable"],
        "excluded_inputs": ["current_or_prior_measurement_values", "peer_payload_content",
                            "event_or_fault_state", "stochastic_delivery_outcomes"],
        "proof_obligation": "By induction, own_age and credits are functions only of the prior action trace; deterministic public pair transitions preserve that property.",
        "compiled_control": "Precompute the same action/identity trace and replay it without online score exchange; identical actions imply identical decoder inputs and task loss.",
        "route_consequence": "Do not implement or native-replay the frozen own_age L26 lease. A future persistent mechanism must react to legal observation content or stochastic local outcomes and beat its compiled-schedule control.",
        "held_opened": False,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--actual", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    cfg, config_bytes = load_config()
    if not args.actual:
        print(json.dumps({"ready": True, "opens_source": False, "writes_output": False}))
        return 0
    parent_path = ROOT / cfg["parent_result"]
    if _sha(parent_path) != cfg["parent_sha256"]:
        raise ValueError("parent hash changed")
    started = time.perf_counter()
    parent = json.loads(parent_path.read_text(encoding="utf-8"))
    result = audit_parent(parent, cfg)
    if CONFIG.read_bytes() != config_bytes:
        raise ValueError("config changed during run")
    output = args.output or ROOT / cfg["output_json"]
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": cfg["schema"],
        "config": cfg,
        "result": result,
        "elapsed_seconds": time.perf_counter() - started,
        "provenance": {
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "git_status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
            "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "parent_sha256": cfg["parent_sha256"],
            "command": sys.argv,
        },
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(output), "status": result["status"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
