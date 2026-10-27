from pathlib import Path
import importlib.util
import json
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts/data"))
spec = importlib.util.spec_from_file_location("local_timeline", ROOT / "scripts/data/fit_dipco_local_timeline.py")
runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)


def _record(node_start, node_end):
    return {"session_id": "S02", "speaker_id": "P05", "start_time": {"close-talk": "00:00:00", "U01": node_start, "U02": "00:00:00", "U03": "00:00:00"},
            "end_time": {"close-talk": "00:00:01", "U01": node_end, "U02": "00:00:01", "U03": "00:00:01"}}


def test_own_node_targets_uses_per_node_not_close_talk_timestamps():
    counts, targets, _ = runner.own_node_targets(json.dumps([_record("00:00:01", "00:00:02")]).encode(), session="S02", speakers=("P05",), seconds=2)
    assert targets[:, 0].tolist() == [0, 1] and targets[:, 1].tolist() == [1, 0]
    assert counts.shape == (2, 3)


def test_missing_own_timestamp_and_any_node_reference_difference_fail():
    bad = _record("00:00:00", "00:00:01"); bad["start_time"]["U03"] = None
    with pytest.raises(ValueError, match="missing own-node"):
        runner.own_node_targets(json.dumps([bad]).encode(), session="S02", speakers=("P05",), seconds=1)
    counts = np.zeros((2, 3), dtype=np.int16); targets = counts.copy(); targets[1, 2] = 1
    with pytest.raises(ValueError, match="differ"):
        runner.assert_reference_equal(counts, targets, np.zeros(2, dtype=np.int16), np.zeros(2, dtype=np.int16), "synthetic")


def test_artifact_duplicate_path_is_deduplicated_but_distinct_paths_reject(tmp_path):
    one, two = tmp_path / "one.npz", tmp_path / "other" / "one.npz"
    one.write_bytes(b"a"); two.parent.mkdir(); two.write_bytes(b"b")
    assert runner._artifact({"artifacts": [{"path": str(one)}], "input_bindings": [{"path": str(one)}]}, "one.npz") == one.resolve()
    with pytest.raises(ValueError, match="one one.npz"):
        runner._artifact({"artifacts": [{"path": str(one)}, {"path": str(two)}]}, "one.npz")


def test_corrupt_stage_artifact_rejects_before_array_load(tmp_path, monkeypatch):
    stage = tmp_path / "prepare"; stage.mkdir(); artifact = stage / "own_targets_private.npz"; artifact.write_bytes(b"bad")
    report = {"complete": True, "provenance": {"commit": "x"}, "artifacts": [{"path": str(artifact), "size_bytes": 3, "sha256": "wrong"}]}
    (stage / "result.json").write_text(json.dumps(report))
    monkeypatch.setattr(runner, "BASE", tmp_path)
    monkeypatch.setattr(runner, "file_evidence", lambda *args, **kwargs: {})
    monkeypatch.setattr(np, "load", lambda *args, **kwargs: pytest.fail("array opened before stage verification"))
    with pytest.raises(ValueError, match="digest"):
        runner._stage_report("prepare", {"commit": "x"}, [])
