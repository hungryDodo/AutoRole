import hashlib
import importlib.util
from itertools import combinations
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/data/run_epa_aqs_pm25_continuous_control.py"
spec = importlib.util.spec_from_file_location("continuous_runner", SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def selection(budget):
    subsets = list(combinations(range(8), budget))
    return {"selected_subset": list(subsets[0]), "node_ids": list(range(8)),
            "fit_grid": list(range(256)), "validation_grid": list(range(256)),
            "candidates": [{"subset": list(s), "fit_scores": [0.] * 256,
                            "validation_scores": [0.] * 256} for s in subsets]}


def comparison(budget):
    row = {"positive_valid": 4, "negative_valid": 1430, "invalid": 24, "evaluable_onsets": 2,
           "attempts": 1458 * budget, "scores": [0.] * 1458,
           "attempted_node_bitmasks": [(1 << budget) - 1] * 1458, "threshold": 1.}
    phases = {phase: {policy: dict(row) for policy in
              ("fit_static", "public_periodic", "variance", "threshold_brier")}
              for phase in ("calibration", "probe")}
    return {**phases, "decision": "NO_DYNAMIC_GAIN"}


def parent():
    params = {"raw_cut_indices": [0, 2916, 4374, 5832], "fit_hours": 2916,
              "calibration_hours": 1458, "probe_hours": 1458,
              "flags": {"cold_probe": True, "warmup_hours": 24},
              "model": {"mean": [14.] * 8, "spatial_covariance": np.eye(8).tolist(), "rho": .5},
              "full_weight": .3, "threshold": 123.}
    plan = {"node_ids": [str(i) for i in range(8)], "coordinates_lat_lon": [[0., 0.]] * 8,
            "fit_id": "chicago_2022", "training_hours": 5832, "offset": -6}
    return {"frozen_parameters": {"chicago_2022": {k: plan for k in ("2", "4")}},
            "cells": {f"chicago_2022:K{k}": {"status": "complete",
                "chronological": {"parameters": params}, "probe_secret": "not transported"} for k in ("2", "4")}}


def test_dry_no_source_parent_or_output(monkeypatch, capsys):
    monkeypatch.setattr(runner.estimator, "_numerical_dirty", lambda: pytest.fail("dirty check on dry run"))
    monkeypatch.setattr(runner.guard, "_output_path", lambda _: pytest.fail("output path on dry run"))
    monkeypatch.setattr(runner.frontier, "load_trace", lambda *_: pytest.fail("native read"))
    assert runner.main([]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["opens_source"] is result["opens_parent"] is result["writes_output"] is False


def test_changed_config_rejected(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text("changed", encoding="utf-8")
    monkeypatch.setattr(runner, "CONFIG", path)
    with pytest.raises(ValueError, match="design changed"):
        runner._config()


def test_parameters_do_not_transfer_probe_or_threshold():
    result = runner._parameters(parent())
    assert set(result) == {"2", "4"}
    assert set(result["2"]) == {"plan", "model", "full_weight"}
    assert "threshold" not in json.dumps(result) and "not transported" not in json.dumps(result)
    broken = parent()
    broken["cells"]["chicago_2022:K2"]["chronological"]["parameters"]["probe_hours"] = 1457
    with pytest.raises(ValueError, match="boundary"):
        runner._parameters(broken)


def test_checks_require_complete_matrix_and_strict_json():
    for k in (2, 4):
        sel, result = selection(k), comparison(k)
        runner._selection_check(sel, k)
        runner._comparison_check(result, k)
        sel["candidates"].pop()
        with pytest.raises(ValueError, match="canonical"):
            runner._selection_check(sel, k)
        result["probe"]["variance"]["attempted_node_bitmasks"][0] = 0
        with pytest.raises(ValueError, match="costs"):
            runner._comparison_check(result, k)
        result = comparison(k)
        result["probe"]["variance"]["threshold"] = float("nan")
        with pytest.raises(ValueError):
            runner._comparison_check(result, k)


def test_dirty_thread_and_output_refusal(monkeypatch):
    monkeypatch.setattr(runner.estimator, "_numerical_dirty", lambda: True)
    with pytest.raises(RuntimeError, match="commit numerical"):
        runner.main(["--actual"])
    monkeypatch.setattr(runner.estimator, "_numerical_dirty", lambda: False)
    for name in runner.guard.THREADS:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="thread"):
        runner.main(["--actual"])
    for name in runner.guard.THREADS:
        monkeypatch.setenv(name, "1")
    monkeypatch.setattr(runner, "_desktop_ready", lambda: None)
    monkeypatch.setattr(runner.guard, "_state", lambda: {"commit": "test"})
    monkeypatch.setattr(runner.guard, "_output_path", lambda _: (_ for _ in ()).throw(FileExistsError("collision")))
    with pytest.raises(FileExistsError, match="collision"):
        runner.main(["--actual"])


def test_worker_limits_and_stage_arguments(tmp_path, monkeypatch):
    for name in runner.guard.THREADS:
        monkeypatch.setenv(name, "1")
    calls = []
    monkeypatch.setattr(runner.estimator, "_worker_limits", lambda: calls.append("limits"))
    monkeypatch.setattr(runner, "_desktop_ready", lambda: calls.append("desktop"))
    monkeypatch.setattr(runner, "_stage", lambda *args: calls.append(args) or {"ready": True})
    monkeypatch.setattr(runner.guard, "_exclusive", lambda path, data: calls.append((path, data)))
    output = tmp_path / "result.json"
    assert runner.main(["--worker-stage", "extract", "--key", "2022", "--temporary", str(tmp_path),
                        "--worker-result", str(output)]) == 0
    assert calls[:2] == ["limits", "desktop"]
    assert calls[2][0:3] == ("extract", "2022", tmp_path)
    assert calls[3][0] == output and calls[3][1]["worker_peak_rss_bytes"] > 0


def test_native_cuts_and_reject_held_year(tmp_path, monkeypatch):
    from run_epa_aqs_pm25_partial_history import _synthetic_annual
    from dataclasses import replace
    annual = _synthetic_annual(2022)
    trace = replace(annual, deployment="chicago", node_ids=annual.node_ids[:8],
                    coordinates_lat_lon=annual.coordinates_lat_lon[:8],
                    values=annual.values[:, :8], observed=annual.observed[:, :8],
                    qualifiers=annual.qualifiers[:, :8])
    plan = {"node_ids": list(trace.node_ids), "coordinates_lat_lon": trace.coordinates_lat_lon.tolist(),
            "fit_id": "chicago_2022", "training_hours": 5832, "offset": -6}
    reference = {"2": {"plan": plan, "model": parent()["cells"]["chicago_2022:K2"]["chronological"]["parameters"]["model"],
                       "full_weight": .3}}
    raw = json.dumps(reference).encode()
    (tmp_path / "reference.json").write_bytes(raw)
    monkeypatch.setattr(runner.frontier, "load_trace", lambda _: trace)
    monkeypatch.setattr(runner, "calibration_slice", lambda annual, plan: None)
    blocks, _, _ = runner._native_blocks(tmp_path, "2", hashlib.sha256(raw).hexdigest())
    assert [len(block.values) for block in blocks] == [2916, 1458, 1458]
    assert blocks[-1].timestamps_gmt[-1] == trace.timestamps_gmt[5831]
    with pytest.raises(ValueError, match="transport"):
        runner._native_blocks(tmp_path, "2", "bad")
    with pytest.raises(ValueError, match="year"):
        runner._stage("extract", "2024", tmp_path, "unused")
    with pytest.raises(ValueError, match="budget"):
        runner._stage("select", "3", tmp_path, "unused")


def test_native_selection_never_receives_probe(tmp_path, monkeypatch):
    fit, calibration, probe, model = (object() for _ in range(4))
    monkeypatch.setattr(runner, "_native_blocks",
                        lambda *_: ((fit, calibration, probe), model, {"full_weight": .3}))
    calls = []
    def select(a, b, supplied_model, **kwargs):
        calls.append((a, b, supplied_model, kwargs))
        return selection(2)
    monkeypatch.setattr(runner, "select_static", select)
    runner._stage("select", "2", tmp_path, "unused", "digest")
    assert calls == [(fit, calibration, model, {"budget": 2, "full_weight": .3})]


@pytest.mark.parametrize("mode", ["projection", "parent_hash", "partial", "complete"])
def test_coordinator_gate_order_projection_and_failure_retention(tmp_path, monkeypatch, mode):
    for name in runner.guard.THREADS:
        monkeypatch.setenv(name, "1")
    raw = json.dumps(parent()).encode()
    parent_path = tmp_path / "parent.json"
    parent_path.write_bytes(raw if mode != "parent_hash" else b"wrong")
    design = {"schema": "test", "id": "test", "output_json": "outputs/result.json",
              "parent": {"artifact": "parent.json"}}
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "_config", lambda: design)
    monkeypatch.setattr(runner, "PARENT_SHA", hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(runner.estimator, "_numerical_dirty", lambda: False)
    monkeypatch.setattr(runner, "_desktop_ready", lambda: None)
    monkeypatch.setattr(runner.guard, "_state", lambda: {"commit": "test"})
    monkeypatch.setattr(runner.guard, "_output_path", lambda config: tmp_path / config["output_json"])
    written, stages = {}, []
    def exclusive(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
        written[path.name] = value
    monkeypatch.setattr(runner.guard, "_exclusive", exclusive)
    def run(command, seconds, memory):
        stage = command[command.index("--worker-stage") + 1]
        key = command[command.index("--key") + 1]
        output = Path(command[command.index("--worker-result") + 1])
        stages.append((stage, key))
        if stage in ("extract", "select", "evaluate"):
            assert stages[:2] == [("gate-select", ""), ("gate-rollout", "")]
        if mode == "partial" and (stage, key) == ("evaluate", "4"):
            raise RuntimeError("worker failed")
        if stage in ("gate-select", "select"):
            value = selection(4 if stage == "gate-select" else int(key))
        elif stage in ("gate-rollout", "evaluate"):
            value = comparison(4 if stage == "gate-rollout" else int(key))
        else:
            value = {"extracted": True}
        value["worker_peak_rss_bytes"] = 123
        exclusive(output, value)
        return (30. if mode == "projection" else .01), 123
    monkeypatch.setattr(runner.guard, "_run", run)
    if mode == "complete":
        assert runner.main(["--actual"]) == 0
        result = written["result.json"]
        assert set(result["cells"]) == set(result["selections"]) == {"2", "4"}
        assert len(result["provenance"]["stages"]) == 7
    else:
        with pytest.raises((TimeoutError, ValueError, RuntimeError)):
            runner.main(["--actual"])
        failure = next(value for name, value in written.items() if ".failed." in name)
        assert failure["status"] == "FAILED_EXECUTION_NOT_SCIENTIFIC_NEGATIVE"
        if mode in ("projection", "parent_hash"):
            assert stages == [("gate-select", ""), ("gate-rollout", "")]
            assert failure["partial_cells"] == {}
        else:
            assert set(failure["partial_cells"]) == {"2"}
            assert set(failure["partial_selections"]) == {"2", "4"}


def _saved_fixture():
    result = {"cells": {}, "selections": {}}
    for k in (2, 4):
        selected = selection(k)
        for row in selected["candidates"]:
            row.update(validation_fn=0, validation_fp=2, fit_fn=0, fit_fp=2)
        result["selections"][str(k)] = selected
        cell = comparison(k)
        for phase in ("calibration", "probe"):
            for policy, row in cell[phase].items():
                row.update(fn=4, fp=0, successes=1458 * k,
                    acquired=[[1. if node < k else None for node in range(8)] for _ in range(1458)],
                    episodes={"rows": [{"start": 40, "stop_exclusive": 44}]})
                if policy == "threshold_brier":
                    row["scores"] = [2. if t == 100 else 0. for t in range(1458)]
                    row["threshold"] = 3.
        result["cells"][str(k)] = cell
    return result


def test_saved_audit_recounts_diagonals_and_crosses_without_refitting():
    data = _saved_fixture()
    audit = runner._audit_saved(data)
    assert audit["native_replay"] is audit["threshold_refit"] is False
    assert len(audit["crossings"]) == 64
    assert [len(t["tied_subsets"]) for t in audit["static_ties"]] == [28, 70]
    crossed = next(r for r in audit["crossings"] if r["budget"] == 4 and r["phase"] == "probe"
                   and r["score_policy"] == "threshold_brier" and r["threshold_policy"] == "public_periodic")
    assert (crossed["fn"], crossed["fp"]) == (4, 1)
    data["cells"]["4"]["probe"]["threshold_brier"]["fn"] = 3
    with pytest.raises(ValueError, match="recount"):
        runner._audit_saved(data)


def tied_members(budget, count):
    return [list(value) for value in list(combinations(range(8), budget))[:count]]


def tied_row(subset):
    budget = len(subset)
    row = dict(comparison(budget)["probe"]["fit_static"])
    row["attempted_node_bitmasks"] = [sum(1 << n for n in subset)] * 1458
    return {"subset": subset, "calibration": dict(row), "probe": dict(row)}


def test_tied_dry_and_incompatible_mode(monkeypatch, capsys):
    monkeypatch.setattr(runner.frontier, "load_trace", lambda *_: pytest.fail("native opened"))
    monkeypatch.setattr(runner.guard, "_output_path", lambda *_: pytest.fail("output opened"))
    assert runner.main(["--tied-static"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["opens_source"] is result["opens_parent"] is result["writes_output"] is False
    with pytest.raises(SystemExit):
        runner.main(["--tied-static", "--audit-saved"])


def test_tied_gate_and_worker_rejections(tmp_path, monkeypatch):
    fit, calibration, probe, model = (object() for _ in range(4))
    monkeypatch.setattr(runner, "_synthetic_blocks", lambda: ((fit, calibration, probe), model))
    calls = []
    def evaluate(cal, pr, supplied, **kwargs):
        calls.append((cal, pr, supplied, kwargs))
        return tied_row(kwargs["subset"])
    monkeypatch.setattr(runner, "evaluate_static", evaluate)
    result = runner._tied_stage("gate-tied", "", tmp_path, "unused", "")
    assert [r["subset"] for r in result["members"]] == tied_members(4, 4)
    assert all(a is calibration and b is probe and m is model and kw["budget"] == 4
               for a, b, m, kw in calls)
    with pytest.raises(ValueError, match="native reference"):
        runner._tied_stage("gate-tied", "2", tmp_path, "unused", "")
    for stage, key in (("tied-evaluate", "2_1"), ("tied-evaluate", "4_4"),
                       ("tied-evaluate", "3_0"), ("select", "2_0")):
        with pytest.raises(ValueError, match="scope"):
            runner._tied_stage(stage, key, tmp_path, "unused", "")
    calls.clear()
    monkeypatch.setattr(runner, "_native_blocks", lambda *_:
        ((fit, calibration, probe), model, {"tied_subsets": tied_members(4, 16), "full_weight": .3}))
    native = runner._tied_stage("tied-evaluate", "4_2", tmp_path, "unused", "sha")
    assert [row["subset"] for row in native["members"]] == tied_members(4, 16)[8:12]
    assert all(a is calibration and b is probe and kw["offset"] == -6 and kw["full_weight"] == .3
               for a, b, _, kw in calls)
    with pytest.raises(ValueError, match="year"):
        runner._tied_stage("extract", "2024", tmp_path, "unused", "")
    with pytest.raises(ValueError, match="reordered"):
        runner._members_check(result["members"][::-1], tied_members(4, 4), 4)
    with pytest.raises(ValueError, match="incomplete"):
        runner._members_check(result["members"][:-1], tied_members(4, 4), 4)


@pytest.mark.parametrize("mode", ["projection", "parent_hash", "selected_hash", "missing",
                                 "reordered", "parity", "partial", "complete"])
def test_tied_coordinator_gates_all_chunks_and_preserves_failure(tmp_path, monkeypatch, mode):
    for name in runner.guard.THREADS:
        monkeypatch.setenv(name, "1")
    membership = {"2": tied_members(2, 4), "4": tied_members(4, 16)}
    chosen = {"selections": {}, "cells": {}}
    for key in ("2", "4"):
        first = tied_row(membership[key][0])
        chosen["selections"][key] = {"selected_subset": first["subset"], "node_ids": [key]}
        chosen["cells"][key] = {p: {"fit_static": first[p]} for p in ("calibration", "probe")}
    if mode == "parity":
        chosen["cells"]["4"]["probe"]["fit_static"]["scores"] = [99.] * 1458
    parent_raw, chosen_raw = json.dumps(parent()).encode(), json.dumps(chosen).encode()
    (tmp_path / "parent.json").write_bytes(b"bad" if mode == "parent_hash" else parent_raw)
    (tmp_path / "chosen.json").write_bytes(b"bad" if mode == "selected_hash" else chosen_raw)
    design = {"schema": "test", "id": "test", "output_json": "outputs/result.json",
        "parent": {"artifact": "parent.json", "sha256": hashlib.sha256(parent_raw).hexdigest()},
        "selection_parent": {"artifact": "chosen.json", "sha256": hashlib.sha256(chosen_raw).hexdigest()},
        "design": {"expected_members": {"2": 4, "4": 16}}}
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "_tied_config", lambda: design)
    monkeypatch.setattr(runner.estimator, "_numerical_dirty", lambda: False)
    monkeypatch.setattr(runner, "_desktop_ready", lambda: None)
    monkeypatch.setattr(runner.guard, "_state", lambda: {"commit": "test"})
    monkeypatch.setattr(runner.guard, "_output_path", lambda config: tmp_path / config["output_json"])
    monkeypatch.setattr(runner, "preprobe_tied_subsets", lambda selected: membership[selected["node_ids"][0]])
    outputs, stages = {}, []
    def exclusive(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
        outputs[path.name] = value
    monkeypatch.setattr(runner.guard, "_exclusive", exclusive)
    def run_stage(args, directory, started, costs, stage, key="", reference_sha=""):
        stages.append((stage, key))
        costs.append({"stage": stage, "key": key, "wall_time_seconds": 20. if mode == "projection" else .01,
                      "peak_rss_bytes": 123})
        if stage == "gate-tied":
            return {"members": [tied_row(s) for s in tied_members(4, 4)]}
        assert stages[0] == ("gate-tied", "")
        if stage == "extract":
            return {}
        if mode == "partial" and key == "4_1":
            raise RuntimeError("worker failed")
        budget, group = map(int, key.split("_"))
        rows = [tied_row(s) for s in membership[str(budget)][group * 4:group * 4 + 4]]
        if key == "4_1" and mode == "missing":
            rows.pop()
        if key == "4_1" and mode == "reordered":
            rows.reverse()
        return {"members": rows}
    monkeypatch.setattr(runner, "_run_stage", run_stage)
    if mode == "complete":
        assert runner.main(["--actual", "--tied-static"]) == 0
        result = outputs["result.json"]
        assert [len(result["cells"][k]["members"]) for k in ("2", "4")] == [4, 16]
        assert all(result["cells"][k]["original_member_parity"] for k in ("2", "4"))
        assert len([s for s, _ in stages if s == "tied-evaluate"]) == 5
    else:
        with pytest.raises((TimeoutError, ValueError, RuntimeError)):
            runner.main(["--actual", "--tied-static"])
        failure = next(value for name, value in outputs.items() if ".failed." in name)
        assert failure["status"] == "FAILED_EXECUTION_NOT_SCIENTIFIC_NEGATIVE"
        if mode in ("projection", "parent_hash", "selected_hash"):
            assert stages == [("gate-tied", "")]
        if mode in ("partial", "missing", "reordered"):
            assert len(failure["partial_cells"]["2"]["members"]) == 4
            assert len(failure["partial_cells"]["4"]["members"]) == 4


def test_saved_audit_cli_never_opens_native_or_parent(tmp_path, monkeypatch, capsys):
    source = tmp_path / "result.json"
    source.write_text(json.dumps(_saved_fixture()), encoding="utf-8")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "_config", lambda: {"output_json": "result.json"})
    monkeypatch.setattr(runner, "RESULT_SHA", hashlib.sha256(source.read_bytes()).hexdigest())
    monkeypatch.setattr(runner, "_stage", lambda *_: pytest.fail("audit reached native stage"))
    monkeypatch.setattr(runner.frontier, "load_trace", lambda *_: pytest.fail("audit opened native"))
    monkeypatch.setattr(runner.guard, "_output_path", lambda design: tmp_path / design["output_json"])
    assert runner.main(["--audit-saved"]) == 0
    assert json.loads(capsys.readouterr().out)["crossings"] == 64
    assert (tmp_path / "result.score_audit.json").is_file()
    source.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="identity"):
        runner.main(["--audit-saved"])
