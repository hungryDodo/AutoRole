import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("reliability_runner", ROOT / "scripts/data/run_locata_reliability_forecast.py")
runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)


def fixture_trace(total=160):
    rng = np.random.default_rng(319)
    trace = {"cuts": 12000 + 960 * np.arange(total), "labels": rng.integers(0, 3, total, dtype=np.uint8)}
    for head in ("energy", "mlp"):
        p = rng.dirichlet([1, 2, 3], (total, 15)).astype(np.float32)
        trace[head + "_posterior"] = p; trace[head + "_predictions"] = p.argmax(-1).astype(np.uint8)
    return trace


def test_dry_run_reads_and_writes_nothing(monkeypatch, capsys):
    monkeypatch.setattr(runner.paid, "load_full_trace", lambda *a: pytest.fail("source read"))
    monkeypatch.setattr(runner.paid.source, "_resources", lambda *a: pytest.fail("resource/output access"))
    assert runner.main([]) == 0
    assert json.loads(capsys.readouterr().out)["forecast_training"] is False


def test_feature_access_is_selected_and_prefix_only():
    trace = fixture_trace(30); p = trace["mlp_posterior"]; node, center = 4, 8
    class Guard:
        ndim, shape = p.ndim, p.shape
        def __len__(self): return len(p)
        def __getitem__(self, key):
            times, requested, channels = key
            assert requested == node
            indices = np.arange(len(p))[times]
            assert np.all((indices >= center - 4) & (indices <= center))
            return p[key]
    changed = p.copy(); changed[center + 1:] = np.roll(changed[center + 1:], 1, axis=-1)
    changed[:, np.arange(15) != node] = 99
    for method in (runner.forecast.current_features, runner.forecast.history_features):
        expected = method(p, node, [center])
        np.testing.assert_array_equal(method(Guard(), node, [center]), expected)
        np.testing.assert_array_equal(method(changed, node, [center]), expected)
        with pytest.raises(TypeError): method(p, node, [center], labels=trace["labels"])
        with pytest.raises(ValueError): method(p, node, [-1])


def test_teacher_excludes_current_and_after_horizon_and_gate_conditions():
    f = runner.forecast; q = np.zeros((30, 15), np.uint8); y = np.zeros(30, np.uint8)
    y[5] = y[16] = 1
    assert f.future_targets(q, y, 0, [5]).item() == 0
    y[6] = y[15] = 1
    assert f.future_targets(q, y, 0, [5]).item() == .2
    baseline = {"mse": .1, "mae": .2}; good = {"mse": .095, "mae": .2}
    assert f.gate(good, baseline, baseline, baseline, [.09]*3+[.11], [.1]*4)
    assert not f.gate({**good, "mse": .0950001}, baseline, baseline, baseline, [.09]*4, [.1]*4)
    assert not f.gate({**good, "mae": .21}, baseline, baseline, baseline, [.09]*4, [.1]*4)
    assert not f.gate(good, baseline, baseline, baseline, [.09]*2+[.11]*2, [.1]*4)
    assert not f.gate(good, baseline, {**baseline, "mse": .09}, baseline, [.09]*4, [.1]*4)


def test_future_teacher_with_history_signal_beats_current_family():
    f = runner.forecast; rng = np.random.default_rng(71); episodes = 200
    p = np.tile(np.array([1, 0, 0], np.float32), (episodes*20, 15, 1)); labels = np.zeros(len(p), np.uint8)
    centers = np.arange(episodes)*20+4
    for t in centers:
        latent = rng.uniform(.1, .9)
        for past in range(t-4, t):
            a = np.clip(latent + rng.normal(0, .015), .01, .99)
            p[past, 0] = (a, (1-a)*.4, (1-a)*.6)
        p[t, 0] = rng.dirichlet([2, 2, 2]).astype(np.float32)
        labels[t+1:t+1+round(10*latent)] = 1
    q = p.argmax(-1).astype(np.uint8); target = f.future_targets(q, labels, 0, centers)
    losses = []
    for method in (f.current_features, f.history_features):
        x = method(p, 0, centers); model = f.fit_ridge(x[:150], target[:150]); _, pred = f.predict(model, x[150:])
        losses.append(np.mean((pred-target[150:])**2))
    assert losses[1] < losses[0]


def test_fold_zero_fit_ignores_held_labels_and_features(monkeypatch):
    trace = fixture_trace(); monkeypatch.setattr(runner, "TOTAL", len(trace["labels"]))
    saved, _, models, _, _, _ = runner.evaluate(trace)
    held = saved["centers"][saved["held_masks"][0]]
    changed = {key: value.copy() for key, value in trace.items()}
    begin, end = int(held[0] - 4), int(held[-1] + 10)
    changed["labels"][begin:end + 1] = (changed["labels"][begin:end + 1] + 1) % 3
    for head in ("energy", "mlp"):
        changed[head + "_posterior"][begin:end + 1] = np.roll(changed[head + "_posterior"][begin:end + 1], 1, axis=-1)
        changed[head + "_predictions"] = changed[head + "_posterior"].argmax(-1).astype(np.uint8)
    _, _, altered, _, _, _ = runner.evaluate(changed)
    assert [m for m in models if m["fold"] == 0] == [m for m in altered if m["fold"] == 0]


@pytest.mark.parametrize("failure", (None, "provenance", "resource"))
def test_synthetic_actual_writer_and_failure_retention(tmp_path, monkeypatch, failure):
    trace = fixture_trace(); monkeypatch.setattr(runner, "TOTAL", len(trace["labels"]))
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner.paid, "load_full_trace", lambda *a: (trace, {"fixture": True}))
    def resources(*args):
        if failure == "resource": raise ValueError("synthetic resource gate")
        return {"fixture": True}
    monkeypatch.setattr(runner.paid.source, "_resources", resources)
    provenance = iter(({"fixture": 1}, {"fixture": 2 if failure == "provenance" else 1}))
    monkeypatch.setattr(runner.paid.pilot, "provenance", lambda: next(provenance))
    paths = [tmp_path / name for name in ("analysis.json", "predictions.npz", "summary.csv")]
    args = ["--actual", "--manifest", "fixture", "--manifest-sha256", runner.paid.MANIFEST_SHA,
            "--output-json", str(paths[0]), "--output-npz", str(paths[1]), "--output-csv", str(paths[2])]
    assert runner.main(args) == int(failure is not None)
    report = json.loads(paths[0].read_text())
    assert report["complete"] is (failure is None)
    if failure == "resource":
        assert "synthetic resource gate" in report["terminal_error"] and not paths[1].exists()
        assert report["forecast_training"] is False
        return
    if failure:
        assert "provenance or instrument changed" in report["terminal_error"]
    assert len(report["models"]) == 16 and len(report["summaries"]) == 40
    assert all(m["model"]["coeff_count"] == 10 and abs(m["model"]["effective_df"] - 5) < 1e-10 for m in report["models"])
    with np.load(paths[1], allow_pickle=False) as saved:
        assert len(saved.files) == 24
        centers = saved["centers"]
        for i in range(4):
            held = centers[saved["held_masks"][i]]; train = centers[saved["train_masks"][i]]
            starts, ends = 12000 + 960 * train - 13439, 12000 + 960 * train + 9600
            assert np.all((ends < 12000 + 960 * held[0] - 13439) | (starts > 12000 + 960 * held[-1] + 9600))
        assert np.all(saved["held_masks"].sum(0) == 1)
    with paths[2].open(newline="") as stream:
        reader = csv.DictReader(stream); assert len(reader.fieldnames) == len(set(reader.fieldnames)); rows = list(reader)
    assert len(rows) == 40
    for text, row in zip(rows, report["summaries"]):
        assert set(text) == set(row)
        for key, value in row.items():
            if key == "calibration": assert json.loads(text[key]) == value
            elif isinstance(value, str): assert text[key] == value
            elif isinstance(value, int): assert int(text[key]) == value
            else: assert float(text[key]) == value


def test_output_alias_and_bad_manifest_fail_before_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner.paid, "load_full_trace", lambda *a: pytest.fail("source opened"))
    args = ["--actual", "--manifest", "fixture", "--manifest-sha256", runner.paid.MANIFEST_SHA,
            "--output-json", str(tmp_path / "same"), "--output-npz", str(tmp_path / "same"), "--output-csv", str(tmp_path / "csv")]
    with pytest.raises(ValueError, match="distinct"):
        runner.main(args)
    args[args.index(runner.paid.MANIFEST_SHA)] = "0" * 64
    with pytest.raises(SystemExit):
        runner.main(args)
    assert list(tmp_path.iterdir()) == []
