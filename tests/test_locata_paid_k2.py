import ast
import csv
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("paid_k2", ROOT / "scripts/data/run_locata_paid_k2.py")
runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)


def model():
    return {"mean": np.zeros(4), "std": np.ones(4),
            "parameter_0": np.array([[2., -.4, -.2], [-.3, 2.5, -.1], [.1, .3, 3.], [.2, -.1, .4]]),
            "parameter_1": np.array([.1, -.2, .3])}


def fixture_trace(total=110):
    rng = np.random.default_rng(390)
    return {"cuts": 12000 + 960*np.arange(total), "labels": rng.integers(0, 3, total, dtype=np.uint8),
            "mlp_posterior": rng.dirichlet([1, 1, 1], (total, 15)).astype(np.float32)}


def test_pair_cold_history_retains_identity_across_sorted_slots():
    total = 110; table = {"single": np.zeros((total, 15), np.uint8), "pair": np.full((total, 105), 2, np.uint8)}
    table["single"][:, 0] = 1
    states = np.array([runner.PAIR_IDS[0, 1], runner.PAIR_IDS[0, 2], runner.PAIR_IDS[2, 3]], np.int16)
    run = runner.simulate_pair(table, states, "stationary_linear", False)
    assert run["age"][50].tolist() == [10, 1] and run["age"][58].tolist() == [10, 9]
    assert run["age"][59].tolist() == [10, 10] and run["age"][100].tolist() == [10, 1]
    assert run["prediction"][50:59].tolist() == [1]*9
    assert run["prediction"][59] == 2 and run["prediction"][100] == 0
    cost = run["costs"]
    assert cost["classifier_calls"] == cost["frontend_calls"] == 220-18
    assert cost["cold_node_steps"] == 18 and cost["switches"] == 2 and cost["activation_events"] == 4
    assert cost["sample_values"] == 2*(12000 + 960*109)
    assert cost["posterior_bytes"] == 12*202 and cost["control_bytes"] == 16
    assert cost["total_declared_macs"] == 23264*202 + 12*110
    with pytest.raises(ValueError, match="retain"):
        runner.simulate_pair(table, np.array([runner.PAIR_IDS[0, 1], runner.PAIR_IDS[2, 3], runner.PAIR_IDS[2, 3]]), "raw_mean", False)


def test_direct_actions_access_only_previous_paid_nodes_and_effect_at_next_lease():
    p = np.tile(np.array([.34, .33, .33], np.float32), (160, 15, 1))
    p[49, 1] = (.1, .8, .1); p[99, 1] = (.1, .8, .1); p[99, 2] = (.1, .8, .1)
    p[149, 1] = (.6, .2, .2); p[149, 3] = (.05, .05, .9)
    expected = np.array([runner.PAIR_IDS[0, 1], runner.PAIR_IDS[1, 2], runner.PAIR_IDS[1, 3], runner.PAIR_IDS[3, 4]])
    class Guard:
        def __len__(self): return len(p)
        def __getitem__(self, key):
            tick, node = key; assert tick in (49, 99, 149)
            assert node in runner.PAIRS[expected[(tick+1)//50-1]]
            return p[key]
    np.testing.assert_array_equal(runner.direct_actions(Guard()), expected)
    future = p.copy(); future[50:] = (.1, .1, .8)
    np.testing.assert_array_equal(runner.direct_actions(future)[:2], expected[:2])
    current = p.copy(); current[49, 0] = (.95, .025, .025)
    changed = runner.direct_actions(current)
    assert changed[0] == expected[0] and changed[1] == runner.PAIR_IDS[0, 2] != expected[1]
    with pytest.raises(TypeError): runner.direct_actions(p, labels=np.zeros(160))


def test_k1_dedup_sender_receiver_arithmetic_parity_and_cost():
    p = fixture_trace(30)["mlp_posterior"]; fitted = model(); tables = runner.build_tables(p, fitted)
    for readout in runner.READOUTS:
        run = runner.simulate_single(tables[readout], 4, readout, True)
        full = runner.simulate_single(tables[readout], 4, readout, False)
        held, receiver = None, []
        for t in range(len(p)):
            if run["emit"][t, 0]:
                active = p[t:t+1, 4:5]
                held = int(active[0, 0].argmax()) if readout == "raw_mean" else int(runner.linear.learned.predict(active, "linear", fitted)[0])
            receiver.append(held)
        np.testing.assert_array_equal(receiver, run["prediction"])
        np.testing.assert_array_equal(run["prediction"], full["prediction"])
        count = int(run["emit"].sum()); costs = run["costs"]
        assert costs["classifier_calls"] == 30 and costs["posterior_bytes"] == count*12
        assert costs["readout_calls"] == 30+count and full["costs"]["readout_calls"] == 30
        if readout == "stationary_linear":
            assert costs["readout_macs"] == 12*(30+count) and costs["calibration_parameter_bytes"] == 368


def test_physical_oracle_matches_tiny_exhaustive_common_replay(monkeypatch):
    monkeypatch.setattr(runner, "LEASE", 3); monkeypatch.setattr(runner, "HISTORY", 2)
    monkeypatch.setattr(runner, "PAIRS", np.array([[0, 1], [0, 2], [1, 2], [3, 4]], np.int8))
    rng = np.random.default_rng(54); labels = rng.integers(0, 3, 7, dtype=np.uint8)
    table = {"single": rng.integers(0, 3, (7, 15), dtype=np.uint8), "pair": rng.integers(0, 3, (7, 4), dtype=np.uint8)}
    initial, edges = runner.oracle_costs(table, labels); optimum = runner.oracle.solve(initial, edges)
    values = []
    for states in itertools.product(range(4), repeat=3):
        try: run = runner.simulate_pair(table, np.array(states), "raw_mean", False)
        except ValueError: continue
        values.append((int(np.count_nonzero(run["prediction"] != labels)), run["costs"]["total_declared_payload_bytes"], run["costs"]["switches"]))
    assert tuple(optimum["objective"].values()) == min(values)


def gate_row(policy, family, f1=.6, accuracy=.7, class1=.8, node=0):
    costs = {key: 10 for key in runner.COST_AXES}; costs["activation_events"] = 1; costs["calibration_parameter_bytes"] = 0
    return {"readout": "raw_mean", "policy": policy, "family": family, "initial_nodes": [node],
            "macro_f1": f1, "accuracy": accuracy, "per_class_f1": [.5, class1, .5], "classifier_calls": 1, **costs}


def test_gate_threshold_losses_caps_dominance_ties_and_oracle_exclusion():
    static = gate_row("static", "static_single_full")
    for change in ({}, {"macro_f1": .61}, {"accuracy": .69}, {"per_class_f1": [.5, .79, .5]}):
        row = gate_row("legal", "direct_retention", .611); row.update(change)
        runner.mark_gates([static.copy(), row], 10)
        assert row["legal_utility_flag"] is (not change)
    candidate = gate_row("candidate", "direct_retention", .62)
    better = gate_row("better", "compiled_anchor", .63); better["sample_values"] = 9
    runner.mark_gates([static.copy(), candidate, better, gate_row("oracle", "hindsight_pair", .99)], 10)
    assert not candidate["legal_utility_flag"] and better["legal_utility_flag"]
    twin = gate_row("twin", "direct_retention", .63); twin["sample_values"] = 9
    runner.mark_gates([static.copy(), better, twin], 10)
    assert better["legal_utility_flag"] and twin["legal_utility_flag"]
    same = gate_row("static2", "static_single_dedup", node=1)
    assert runner.mark_gates([same, static.copy()], 10)["best_static"]["policy"] == "static"
    for field in ("total_declared_macs", "classifier_calls", "total_declared_payload_bytes"):
        bad = gate_row("bad", "direct_retention", .63); bad[field] = 10**9
        with pytest.raises(ValueError, match="cap"): runner.mark_gates([static.copy(), bad], 10)


def test_dry_run_never_loads_inputs(monkeypatch, capsys):
    monkeypatch.setattr(runner, "load_linear", lambda: pytest.fail("model read"))
    monkeypatch.setattr(runner.paid, "load_full_trace", lambda *a: pytest.fail("trace read"))
    assert runner.main([]) == 0
    assert json.loads(capsys.readouterr().out)["writes_output"] is False


@pytest.mark.parametrize("failure", (None, "resource", "provenance"))
def test_full_synthetic_writer_and_failure_guards(tmp_path, monkeypatch, failure):
    trace = fixture_trace(); monkeypatch.setattr(runner, "TOTAL", len(trace["labels"])); monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "load_linear", lambda: (model(), {"synthetic": True}))
    monkeypatch.setattr(runner.paid, "load_full_trace", lambda *a: (trace, {"synthetic": True}))
    def resources(*args):
        if failure == "resource": raise ValueError("synthetic resource gate")
        return {"synthetic": True}
    monkeypatch.setattr(runner.paid.source, "_resources", resources)
    values = iter(({"fixture": 1}, {"fixture": 2 if failure == "provenance" else 1}))
    monkeypatch.setattr(runner.paid.pilot, "provenance", lambda: next(values))
    paths = [tmp_path / name for name in ("analysis.json", "trajectories.npz", "summary.csv")]
    args = ["--actual", "--manifest", "synthetic", "--manifest-sha256", runner.paid.MANIFEST_SHA,
            "--output-json", str(paths[0]), "--output-npz", str(paths[1]), "--output-csv", str(paths[2])]
    assert runner.main(args) == int(failure is not None)
    report = json.loads(paths[0].read_text()); assert report["complete"] is (failure is None)
    if failure:
        assert ("synthetic resource gate" if failure == "resource" else "provenance or instrument changed") in report["terminal_error"]
    if failure == "resource": assert not paths[1].exists(); return
    assert len(report["summaries"]) == 276
    with np.load(paths[1], allow_pickle=False) as saved:
        assert len(saved.files) == 1389
        np.testing.assert_array_equal(saved["cuts"], trace["cuts"])
        for row in report["summaries"]:
            prefix = row["readout"] + "__" + row["policy"] + "__"
            assert saved[prefix+"prediction"].shape == (110,)
    with paths[2].open(newline="") as stream:
        reader = csv.DictReader(stream); assert len(reader.fieldnames) == len(set(reader.fieldnames)); rows = list(reader)
    assert len(rows) == 276
    for text, row in zip(rows, report["summaries"]):
        assert set(text) == set(row)
        for key, value in row.items():
            if isinstance(value, str): assert text[key] == value
            else: assert ast.literal_eval(text[key]) == value


def test_bad_paths_and_manifest_fail_before_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "load_linear", lambda: pytest.fail("model read"))
    args = ["--actual", "--manifest", "synthetic", "--manifest-sha256", runner.paid.MANIFEST_SHA,
            "--output-json", str(tmp_path / "same"), "--output-npz", str(tmp_path / "same"), "--output-csv", str(tmp_path / "csv")]
    with pytest.raises(ValueError, match="distinct"): runner.main(args)
    args[args.index(runner.paid.MANIFEST_SHA)] = "0"*64
    with pytest.raises(SystemExit): runner.main(args)
    assert list(tmp_path.iterdir()) == []
