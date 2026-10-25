import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("send_change", ROOT / "scripts/data/run_locata_send_on_change.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def posterior(classes):
    values = np.zeros((len(classes), 15, 3), np.float32)
    for tick, value in enumerate(classes):
        values[tick, :, value] = 1.
    return values


def test_always_same_sends_once_but_infers_every_step():
    run = runner.simulate(posterior([0, 0, 0, 0]), 3)
    assert run["send"].tolist() == [True, False, False, False]
    assert run["infer"].all() and run["prediction"].tolist() == [0, 0, 0, 0]
    assert run["steps_since_payload"].tolist() == [0, 1, 2, 3]
    assert run["costs"]["frontend_calls"] == run["costs"]["classifier_calls"] == 4
    assert run["costs"]["payload_bytes"] == 16


def test_all_change_and_revisit_send_every_new_class():
    changing = runner.simulate(posterior([0, 1, 2, 1]), 0)
    revisit = runner.simulate(posterior([0, 1, 0]), 0)
    assert changing["send"].all() and changing["steps_since_payload"].tolist() == [0] * 4
    assert revisit["send"].all() and revisit["prediction"].tolist() == [0, 1, 0]


def test_selected_node_guard_rejects_inactive_or_bulk_access():
    values = posterior([0, 1, 1, 2]); node = 7

    class Guard:
        shape, dtype, ndim = values.shape, values.dtype, values.ndim
        def __len__(self): return len(values)
        def __getitem__(self, key):
            assert isinstance(key, tuple) and len(key) == 2
            tick, requested = key
            assert isinstance(tick, (int, np.integer)) and requested == node
            return values[key]

    run = runner.simulate(Guard(), node)
    assert run["prediction"].tolist() == [0, 1, 1, 2]


def test_simulate_never_accepts_labels_or_wrong_shape():
    with pytest.raises(TypeError):
        runner.simulate(posterior([0]), 0, np.array([0]))
    with pytest.raises(ValueError):
        runner.simulate(np.zeros((1, 15, 3), np.float64), 0)


def test_quality_parity_requires_exact_parent_metrics_and_payload_bound():
    labels = np.array([0, 1, 1], np.uint8); run = runner.simulate(posterior([0, 1, 1]), 0)
    quality = runner.pilot.metrics(labels, run["prediction"])
    quality.update(errors=0, class_counts=[1, 2, 0])
    parent = {**quality, "sample_values": run["costs"]["sample_values"],
              "frontend_calls": run["costs"]["frontend_calls"], "classifier_calls": run["costs"]["classifier_calls"],
              "classifier_macs": run["costs"]["classifier_calls"] * 12, "control_bytes": 4,
              "activation_events": 1, "switches": 0,
              "total_declared_payload_bytes": run["costs"]["payload_bytes"]}
    assert runner._assert_parent_parity(parent, run, labels, "energy") == quality
    for field, value, error in (("errors", 1, "quality"), ("frontend_calls", 4, "cost parity"),
                                ("control_bytes", 5, "cost parity"), ("classifier_macs", 1, "cost parity"),
                                ("total_declared_payload_bytes", run["costs"]["payload_bytes"] - 1, "cost parity")):
        changed = dict(parent); changed[field] = value
        with pytest.raises(ValueError, match=error):
            runner._assert_parent_parity(changed, run, labels, "energy")


def test_bad_parent_sha_is_rejected_before_parent_read():
    with pytest.raises(ValueError, match="SHA pin"):
        runner.load_parent(runner.PARENT, "0" * 64)


def test_dry_run_opens_no_inputs(monkeypatch, capsys):
    monkeypatch.setattr(runner, "load_parent", lambda *args: pytest.fail("parent opened"))
    monkeypatch.setattr(runner.paid, "load_full_trace", lambda *args: pytest.fail("trace opened"))
    assert runner.main([]) == 0
    assert json.loads(capsys.readouterr().out)["writes_output"] is False


@pytest.mark.parametrize("failure", ("parent_pin", "resource", "provenance", "output_alias"))
def test_actual_guards_retain_failure_report(tmp_path, monkeypatch, failure):
    output, npz, csv = tmp_path / "analysis.json", tmp_path / "trajectory.npz", tmp_path / "summary.csv"
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    if failure == "parent_pin":
        monkeypatch.setattr(runner.source, "_resources", lambda *args: {"ok": True})
        monkeypatch.setattr(runner, "load_parent", lambda *args: (_ for _ in ()).throw(ValueError("bad parent")))
    elif failure == "resource":
        monkeypatch.setattr(runner.source, "_resources", lambda *args: (_ for _ in ()).throw(ValueError("gate")))
    elif failure != "output_alias":
        monkeypatch.setattr(runner.source, "_resources", lambda *args: {"ok": True})
        monkeypatch.setattr(runner, "load_parent", lambda *args: ({}, {}))
        monkeypatch.setattr(runner.paid, "load_full_trace", lambda *args: ({"cuts": runner.INITIAL + runner.STRIDE * np.arange(runner.TOTAL), "labels": np.zeros(runner.TOTAL, np.uint8)}, {}))
        monkeypatch.setattr(runner, "evaluate", lambda *args: ({"fixture": np.array([1], np.uint8)}, []))
        values = iter(({"x": 1}, {"x": 2}))
        monkeypatch.setattr(runner.pilot, "provenance", lambda: next(values))
    args = ["--actual", "--manifest", "manifest", "--manifest-sha256", runner.paid.MANIFEST_SHA,
            "--output-json", str(output), "--output-npz", str(output if failure == "output_alias" else npz), "--output-csv", str(csv)]
    if failure == "output_alias":
        with pytest.raises(ValueError, match="distinct"):
            runner.main(args)
    else:
        assert runner.main(args) == 1
        body = json.loads(output.read_text())
        assert not body["complete"]
        expected = {"parent_pin": "bad parent", "resource": "gate", "provenance": "provenance or instrument changed"}
        assert expected[failure] in body["terminal_error"]
