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


def test_causal_mean5_warmup_tie_and_fixed_costs():
    values = posterior([0, 1, 1, 1, 1, 1])
    run = runner.simulate(values, 0, "causal_mean5")
    expected = np.array([[1, 0, 0], [.5, .5, 0], [1/3, 2/3, 0], [.25, .75, 0], [.2, .8, 0], [0, 1, 0]], np.float32)
    np.testing.assert_array_equal(run["decoded_posterior"], expected)
    assert run["infer"].all() and run["decoded_posterior"].dtype == np.float32
    assert run["costs"]["scalar_adds"] == 3 * (0 + 1 + 2 + 3 + 4 + 4)
    assert run["costs"]["persistent_decoder_state_bytes"] == 66
    assert run["costs"]["divisions"] == 18 and run["costs"]["buffer_writes"] == 18


def test_causal_mean5_changes_from_raw_and_has_no_future_access():
    raw = posterior([0, 1, 1]); values = raw.copy()
    direct = runner.simulate(values, 0, "raw")
    mean = runner.simulate(values, 0, "causal_mean5")
    assert direct["prediction"].tolist() == [0, 1, 1]
    assert mean["prediction"].tolist() == [0, 0, 1]


def test_causal_prefix_current_and_selected_access_guards():
    values = posterior([0, 0, 1, 1, 2, 2]); node = 4
    first = runner.simulate(values, node, "causal_mean5")
    changed = values.copy(); changed[4:, node, :] = (0, 1, 0)
    second = runner.simulate(changed, node, "causal_mean5")
    for name in ("prediction", "send", "decoded_posterior"):
        np.testing.assert_array_equal(first[name][:4], second[name][:4])
    class Guard:
        shape, dtype, ndim = values.shape, values.dtype, values.ndim
        def __init__(self): self.next_tick = 0
        def __len__(self): return len(values)
        def __getitem__(self, key):
            assert key == (self.next_tick, node)
            self.next_tick += 1
            return values[key]
    for mode in ("raw", "causal_mean5"):
        runner.simulate(Guard(), node, mode)
    current = np.tile(np.array([.51, .49, 0], np.float32), (6, 15, 1))
    modified = current.copy(); modified[2, node] = (0, 1, 0)
    before, after = (runner.simulate(p, node, "causal_mean5") for p in (current, modified))
    np.testing.assert_array_equal(before["decoded_posterior"][:2], after["decoded_posterior"][:2])
    assert before["prediction"][2] == 0 and after["prediction"][2] == 1


def test_causal_ring_reference_and_normalized_float32_tie():
    values = np.zeros((6, 15, 3), np.float32)
    values[:, :, 0] = 1
    values[1, :, :] = (.2, .8, 0); values[2, :, :] = (.2, .8, 0)
    run = runner.simulate(values, 0, "causal_mean5")
    expected = np.mean(values[1:6, 0].astype(np.float64), axis=0).astype(np.float32)
    np.testing.assert_array_equal(run["decoded_posterior"][5], expected)
    tie = np.zeros((2, 15, 3), np.float32); tie[0, :, 0] = 1; tie[1, :, 1] = 1
    assert runner.simulate(tie, 0, "causal_mean5")["prediction"].tolist() == [0, 0]
    rounding = np.tile(np.array([.5, .5, 0], np.float32), (5, 15, 1))
    rounding[4, :, :] = (.5 - 2**-24, .5 + 2**-24, 0)
    assert rounding[:, 0].astype(np.float64).mean(0).argmax() == 1
    wire = runner.simulate(rounding, 0, "causal_mean5")
    np.testing.assert_array_equal(wire["decoded_posterior"][4], [.5, .5, 0])
    assert wire["prediction"][4] == 0


def _gate_row(head, node, f1, acc=.8, c1=.7, payload=10):
    return {"head": head, "node": node, "macro_f1": f1, "accuracy": acc, "per_class_f1": [.6, c1, .7], "payload_bytes": payload, "raw_payload_bytes": payload}


def test_per_head_gate_accepts_and_rejects_each_condition_and_ties():
    static = {(h, n): _gate_row(h, n, .5, .8, .7) for h in ("energy", "mlp") for n in range(15)}
    static["energy", 1] = _gate_row("energy", 1, .5, .81, .7)
    rows = [_gate_row("energy", 2, .511, .81, .7), _gate_row("energy", 3, .51, .81, .7),
            _gate_row("energy", 4, .52, .8, .7), _gate_row("energy", 5, .52, .81, .69),
            _gate_row("energy", 6, .52, .81, .7, 11), _gate_row("mlp", 0, .6, .79, .7)]
    rows[4]["raw_payload_bytes"] = 10
    gate = runner._gate(rows, static)
    assert gate["any_row"] and gate["per_head"]["energy"]["best_static_node"] == 1
    assert gate["per_head"]["energy"]["eligible_rows"] == ["n2"]
    assert gate["per_head"]["mlp"]["eligible_rows"] == []
    assert gate["per_head"]["mlp"]["best_static_node"] == 0
    static["mlp", 0]["macro_f1"] = .9
    assert runner._gate(rows, static)["per_head"]["energy"]["eligible_rows"] == ["n2"]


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
    for mode in ("raw", "causal_mean5"):
        with pytest.raises(TypeError):
            runner.simulate(posterior([0]), 0, decoder=mode, labels=np.array([0]))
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


@pytest.mark.parametrize("drift", (False, True))
def test_causal_actual_pipeline_on_synthetic_trace(tmp_path, monkeypatch, drift):
    import ast
    import csv
    labels = np.array([0, 1, 2, 1, 0, 2], np.uint8)
    monkeypatch.setattr(runner, "TOTAL", len(labels))
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    trace = {"cuts": runner.INITIAL + runner.STRIDE * np.arange(len(labels)), "labels": labels,
             "energy_posterior": posterior([0, 1, 2, 1, 0, 2]), "mlp_posterior": posterior([0, 2, 1, 1, 0, 2])}
    static, baseline = {}, {}
    for head in ("energy", "mlp"):
        for node in range(15):
            raw = runner.simulate(trace[head + "_posterior"], node)
            quality = runner.pilot.metrics(labels, raw["prediction"])
            quality.update(errors=int(np.count_nonzero(labels != raw["prediction"])), class_counts=[2, 2, 2])
            static[head, node] = {**quality, "sample_values": runner.INITIAL + runner.STRIDE * 5,
                                 "frontend_calls": 6, "classifier_calls": 6, "classifier_macs": 6 * (12 if head == "energy" else 23264),
                                 "control_bytes": 4, "switches": 0, "activation_events": 1, "total_declared_payload_bytes": 76}
            baseline[head, node] = {**quality, "payload_bytes": raw["costs"]["payload_bytes"]}
    monkeypatch.setattr(runner, "load_parent", lambda *args: ({}, static))
    monkeypatch.setattr(runner, "load_baseline", lambda *args: ({}, baseline))
    monkeypatch.setattr(runner.paid, "load_full_trace", lambda *args: (trace, {"synthetic": True}))
    monkeypatch.setattr(runner.source, "_resources", lambda *args: {"synthetic": True})
    provenance = iter(({"fixture": 1}, {"fixture": 2 if drift else 1}))
    monkeypatch.setattr(runner.pilot, "provenance", lambda: next(provenance))
    paths = [tmp_path / name for name in ("analysis.json", "trajectories.npz", "summary.csv")]
    args = ["--actual", "--decoder", "causal_mean5", "--manifest", "synthetic", "--manifest-sha256", runner.paid.MANIFEST_SHA,
            "--output-json", str(paths[0]), "--output-npz", str(paths[1]), "--output-csv", str(paths[2])]
    assert runner.main(args) == int(drift)
    report = json.loads(paths[0].read_text())
    assert report["complete"] is (not drift)
    if drift:
        assert "provenance or instrument changed" in report["terminal_error"]
    assert report["schema"] == runner.CAUSAL_SCHEMA and len(report["summaries"]) == 30
    assert report["global_gate"] == runner._gate(report["summaries"], static)
    with np.load(paths[1], allow_pickle=False) as saved:
        assert len(saved.files) == 182
        np.testing.assert_array_equal(saved["cuts"], trace["cuts"])
        np.testing.assert_array_equal(saved["labels"], labels)
        for row in report["summaries"]:
            key = f"{row['head']}__n{row['node']}__"
            assert saved[key + "decoded_posterior"].shape == (6, 3)
            assert saved[key + "infer"].all() and row["classifier_calls"] == 6
            original = baseline[row["head"], row["node"]]
            assert row["delta_macro_f1"] == row["macro_f1"] - original["macro_f1"]
            assert row["payload_delta_bytes"] == row["payload_bytes"] - original["payload_bytes"]
    with paths[2].open(newline="") as stream:
        reader = csv.DictReader(stream); assert len(reader.fieldnames) == len(set(reader.fieldnames))
        rows = list(reader)
    assert len(rows) == 30
    for textrow, row in zip(rows, report["summaries"]):
        assert set(textrow) == set(row)
        for key, value in row.items():
            if isinstance(value, str): assert textrow[key] == value
            else: assert ast.literal_eval(textrow[key]) == value
