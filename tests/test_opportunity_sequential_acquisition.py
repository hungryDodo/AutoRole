from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess

import numpy as np
import pytest
import yaml

from autorole.train.opportunity_sequential_acquisition import (
    ANCHOR_FEATURE_DIM,
    anchor_features,
    fit_conditional_loss_knn,
    predict_conditional_losses,
    shift_schedules,
    validate_sequential_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/opportunity_sequential_anchor_acquisition.yaml"
RUNNER = ROOT / "scripts/data/run_opportunity_sequential_anchor_acquisition.py"


def _config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def _summarize(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    observed = mask.astype(bool)
    result = np.zeros((13, 4), dtype=np.float64)
    for channel in range(13):
        rows = np.flatnonzero(observed[:, channel])
        if len(rows):
            column = values[rows, channel]
            result[channel] = (column.mean(), column.std(), column[-1], len(rows) / len(values))
    return result.reshape(-1)


def _record() -> SimpleNamespace:
    rng = np.random.default_rng(11)
    return SimpleNamespace(
        values=rng.normal(size=(180, 5, 13)),
        mask=np.ones((180, 5, 13), dtype=np.float64),
    )


API = SimpleNamespace(
    summarize_segment=_summarize,
    window_starts_for_run=lambda steps: (32, 96),
)


def test_config_freezes_sequential_information_cut() -> None:
    config = validate_sequential_config(_config())
    assert config["source"]["allowed_subjects"] == [1, 2]
    assert "second_reporter_current_value_before_selection" in config["method"]["forbidden_input"]
    assert config["method"]["neighbors"] == 64
    attacked = deepcopy(config)
    attacked["method"]["input"].append("second_reporter_current_value")
    with pytest.raises(ValueError, match="information boundary"):
        validate_sequential_config(attacked)


def test_anchor_feature_ignores_unacquired_reporter_and_future() -> None:
    record = _record()
    original = anchor_features(record, target=0, anchor=1, api=API)
    assert original.shape == (2, ANCHOR_FEATURE_DIM)

    peer = _record()
    peer.values = record.values.copy()
    peer.mask = record.mask.copy()
    peer.values[:, 2] += 10_000
    np.testing.assert_array_equal(
        original, anchor_features(peer, target=0, anchor=1, api=API)
    )

    future = _record()
    future.values = record.values.copy()
    future.mask = record.mask.copy()
    future.values[96:, 1] += 10_000
    changed = anchor_features(future, target=0, anchor=1, api=API)
    np.testing.assert_array_equal(original[0], changed[0])
    assert not np.array_equal(original[1], changed[1])


def test_anchor_feature_changes_only_after_paid_anchor_changes() -> None:
    record = _record()
    original = anchor_features(record, target=0, anchor=1, api=API)
    changed = _record()
    changed.values = record.values.copy()
    changed.mask = record.mask.copy()
    changed.values[32:96, 1] += 3
    rebuilt = anchor_features(changed, target=0, anchor=1, api=API)
    assert not np.array_equal(original[0], rebuilt[0])
    np.testing.assert_array_equal(original[1], rebuilt[1])


def test_conditional_loss_knn_selects_context_dependent_partner() -> None:
    features = np.zeros((6, ANCHOR_FEATURE_DIM), dtype=np.float64)
    features[:, 0] = [-2, -1.8, 0, 0.1, 2, 1.8]
    losses = np.asarray([
        [0, 3, 3], [0.1, 3, 3], [3, 0, 3], [3, 0.1, 3], [3, 3, 0], [3, 3, 0.1]
    ])
    fitted = fit_conditional_loss_knn(features, losses, neighbors=2)
    query = np.zeros((3, ANCHOR_FEATURE_DIM), dtype=np.float64)
    query[:, 0] = [-1.9, 0.05, 1.9]
    prediction, distance = predict_conditional_losses(fitted, query)
    assert np.argmin(prediction, axis=1).tolist() == [0, 1, 2]
    assert np.all(distance >= 0)


def test_schedule_shift_is_nonzero_within_each_run_and_deterministic() -> None:
    schedules = {
        "S1-ADL1": np.arange(30, dtype=np.int8).reshape(6, 5) % 6,
        "S2-ADL1": np.arange(40, dtype=np.int8).reshape(8, 5) % 6,
    }
    first, offsets = shift_schedules(schedules, seed=91)
    second, repeated = shift_schedules(schedules, seed=91)
    assert offsets == repeated
    assert all(offsets[group] > 0 for group in offsets)
    for group in schedules:
        np.testing.assert_array_equal(first[group], second[group])
        assert sorted(first[group].reshape(-1).tolist()) == sorted(schedules[group].reshape(-1).tolist())


def test_dry_run_is_data_free_and_write_free(tmp_path: Path) -> None:
    output = tmp_path / "must-not-exist.json"
    completed = subprocess.run(
        [
            str(ROOT / ".venv/bin/python"),
            str(RUNNER),
            "--dry-run",
            "--data-root",
            str(tmp_path / "missing"),
            "--output-json",
            str(output),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["ready"] is True
    assert payload["allowed_subjects"] == [1, 2]
    assert payload["forbidden_subjects"] == [3, 4]
    assert payload["writes_output"] is False
    assert output.exists() is False
