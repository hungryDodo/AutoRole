import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/data"))
    spec = importlib.util.spec_from_file_location(
        "own_age_compileability", ROOT / "scripts/data/run_indoor_own_age_compileability_audit.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_readiness_does_not_open_parent(monkeypatch, capsys):
    module = runner(monkeypatch)
    monkeypatch.setattr(module, "audit_parent", lambda *_: pytest.fail("parent opened"))
    assert module.main([]) == 0
    assert '"opens_source": false' in capsys.readouterr().out


def _cfg():
    return {
        "threshold": 4.0,
        "block_steps": 26,
        "quota": 6,
        "credit_period": 13,
        "credit_refill": 3,
        "credit_capacity": 123,
        "expected_channels": 2,
    }


def test_own_age_trace_is_value_invariant_and_compiled_exact(monkeypatch):
    module = runner(monkeypatch)
    from autorole.data.local_control_loop import run_local_control

    steps, nodes = 53, 3
    edges = [[0, 1], [1, 2]]
    dynamic = run_local_control(
        np.zeros((steps, nodes, 2)), module._age_policies(nodes, _cfg()),
        module._Mesh(nodes, edges), credit_period=13, credit_refill=3, credit_capacity=123,
    )
    result = module.sourcefree_equivalence(dynamic.sense, edges, _cfg())
    assert result["value_perturbation_action_invariant"]
    assert result["compiled_trace_exact"] and result["parent_trace_exact"]
    assert result["costs"]["coordination_frames"] == 0


def test_parent_audit_rejects_four_identical_value_free_panels(monkeypatch):
    module = runner(monkeypatch)
    from autorole.data.local_control_loop import run_local_control

    cfg = _cfg() | {
        "parent_arm": "quota_age",
        "expected_steps": 53,
        "expected_nodes": 3,
        "expected_panels": ["r1/selection", "r1/replication", "r2/selection", "r2/replication"],
    }
    edges = [[0, 1], [1, 2]]
    trace = run_local_control(
        np.zeros((53, 3, 2)), module._age_policies(3, cfg), module._Mesh(3, edges),
        credit_period=13, credit_refill=3, credit_capacity=123,
    )
    arm = {"sensing_actions": trace.sense.tolist(), "costs": {
        "sense_count": trace.costs.sense_count,
        "report_count": trace.costs.report_count,
        "action_switches": trace.costs.action_switches,
    }}
    parent = {"schema": "autorole.indoor_local_control_pilot.v1", "result": {
        "status": "LOCAL_CONTROL_PILOT_COMPLETE", "geometry": {"undirected_edges": edges},
        "rosters": {roster: {phase: {"arms": {"quota_age": arm}}
                              for phase in ("selection", "replication")}
                    for roster in ("r1", "r2")},
    }}
    result = module.audit_parent(parent, cfg)
    assert result["status"] == "REJECT_OWN_AGE_LEASE_AS_ONLINE_ADAPTATION"
    assert result["panel_count"] == 4 and len(result["unique_action_hashes"]) == 1
    assert not result["held_opened"]


def test_parent_audit_retains_panel_drift_for_review(monkeypatch):
    module = runner(monkeypatch)
    cfg = _cfg() | {
        "parent_arm": "quota_age", "expected_steps": 1, "expected_nodes": 1,
        "expected_panels": ["r1/selection", "r1/replication", "r2/selection", "r2/replication"],
    }
    arm = {"sensing_actions": [[True]], "costs": {
        "sense_count": 1, "report_count": 1, "action_switches": 0,
    }}
    parent = {"schema": "autorole.indoor_local_control_pilot.v1", "result": {
        "status": "LOCAL_CONTROL_PILOT_COMPLETE", "geometry": {"undirected_edges": []},
        "rosters": {r: {p: {"arms": {"quota_age": arm}}
                         for p in ("selection", "replication")} for r in ("r1", "r2")},
    }}
    parent["result"]["rosters"]["r2"]["replication"]["arms"]["quota_age"] = {
        "sensing_actions": [[False]], "costs": {
            "sense_count": 0, "report_count": 0, "action_switches": 0,
        }}
    result = module.audit_parent(parent, cfg)
    assert result["status"] == "REVIEW_COMPILEABILITY"
    assert len(result["unique_action_hashes"]) == 2
