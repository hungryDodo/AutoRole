from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest
import yaml

from autorole.data.mhealth import NODE_IDS, SEALED_SUBJECTS, SUBJECTS
from autorole.data.types import SensorGraphData
from autorole.train.compute_acquisition_models import (
    counterfactual_action_log_probabilities,
    fit_value_bidder,
    local_bidder_features,
    predict_value_bids,
    true_action_utilities,
)
from autorole.train.mhealth_compute_acquisition import (
    _shift_within_segments,
    validate_pilot_config,
)
from autorole.train.mhealth_compute_windows import (
    ACTIVITY_IDS,
    NODE_COUNT,
    TEMPORAL_BINS,
    build_mhealth_compute_windows,
    fit_mhealth_channel_stats,
    mhealth_activity_labels,
    normalized_mhealth_compute_features,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/mhealth_compute_acquisition_pilot.yaml"
RUNNER = ROOT / "scripts/data/run_mhealth_compute_acquisition_pilot.py"


def _config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def _synthetic_mhealth() -> SensorGraphData:
    values: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    groups: list[dict[str, int]] = []
    offset = 0
    for subject in SUBJECTS:
        subject_values, subject_labels = [], []
        for activity in ACTIVITY_IDS:
            steps = 128 if activity == 1 else 64
            time = np.arange(steps, dtype=np.float32)[:, None, None]
            node = np.arange(NODE_COUNT, dtype=np.float32)[None, :, None]
            channel = np.arange(3, dtype=np.float32)[None, None, :]
            subject_values.append(subject * 10 + activity + node + channel + time / 100)
            subject_labels.append(np.full(steps, activity, dtype=np.int64))
            if activity == 1:
                subject_values.append(np.zeros((7, NODE_COUNT, 3), dtype=np.float32))
                subject_labels.append(np.zeros(7, dtype=np.int64))
        joined = np.concatenate(subject_values)
        joined_labels = np.concatenate(subject_labels)
        values.append(joined)
        labels.append(joined_labels)
        groups.append({"subject": subject, "start": offset, "stop": offset + len(joined)})
        offset += len(joined)
    x = np.concatenate(values).astype(np.float32)
    return SensorGraphData(
        x=x,
        mask=np.ones_like(x),
        timestamps=np.arange(len(x), dtype=np.float64) / 50,
        node_ids=list(NODE_IDS),
        channel_names=["accel_x", "accel_y", "accel_z"],
        labels={"activity": np.concatenate(labels)},
        metadata={
            "dataset": "mhealth",
            "opened_subjects": list(SUBJECTS),
            "sealed_subjects": list(SEALED_SUBJECTS),
            "sealed_subject_members_opened": False,
            "group_ranges": groups,
        },
    )


def test_config_freezes_information_boundary_and_historical_recipe() -> None:
    config = _config()
    parsed = validate_pilot_config(config)
    assert parsed["models"]["base_seed"] == 20260826
    assert "peer_features" in parsed["selector"]["forbidden_input"]
    assert parsed["source"]["forbidden_subjects"] == [7, 8, 9, 10]
    attacked = deepcopy(config)
    attacked["selector"]["forbidden_input"].remove("current_activity_label")
    with pytest.raises(ValueError, match="information boundary"):
        validate_pilot_config(attacked)


def test_windows_reset_at_gap_activity_and_subject_boundaries() -> None:
    data = _synthetic_mhealth()
    windows = build_mhealth_compute_windows(data)
    assert len(windows.subjects) == len(SUBJECTS) * (len(ACTIVITY_IDS) + 1)
    assert set(windows.activity_ids.tolist()) == set(ACTIVITY_IDS)
    assert np.all(windows.activity_ids > 0)
    for subject in SUBJECTS:
        rows = np.flatnonzero(windows.subjects == subject)
        first = rows[windows.activity_ids[rows] == 1]
        assert windows.ordinals[first].tolist() == [0, 1]
        assert len(set(windows.segments[first].tolist())) == 1
        assert windows.ordinals[rows[windows.activity_ids[rows] == 2]].tolist() == [0]


def test_normalization_uses_only_declared_outer_train_subjects() -> None:
    data = _synthetic_mhealth()
    windows = build_mhealth_compute_windows(data)
    stats = fit_mhealth_channel_stats(data, (1, 2, 3, 4, 5))
    tiny = normalized_mhealth_compute_features(windows, stats, rich=False)
    rich = normalized_mhealth_compute_features(windows, stats, rich=True)
    assert tiny.shape == (len(windows.subjects), NODE_COUNT, 9)
    assert rich.shape == (len(windows.subjects), NODE_COUNT, TEMPORAL_BINS * 9)
    assert mhealth_activity_labels(windows).shape == (len(windows.subjects),)

    changed = _synthetic_mhealth()
    changed.x[changed.metadata["group_ranges"][-1]["start"] :] += 1_000_000
    changed_stats = fit_mhealth_channel_stats(changed, (1, 2, 3, 4, 5))
    np.testing.assert_array_equal(stats.mean, changed_stats.mean)
    np.testing.assert_array_equal(stats.scale, changed_stats.scale)


def test_local_features_and_shared_bidder_are_node_permutation_equivariant() -> None:
    rng = np.random.default_rng(5)
    moments = rng.normal(size=(12, 3, 9)).astype(np.float32)
    raw = rng.normal(size=(12, 3, 4))
    logp = raw - np.log(np.exp(raw).sum(axis=2, keepdims=True))
    features = local_bidder_features(moments, logp, np.linspace(0, 1, 12))
    utilities = rng.normal(size=(12, 3))
    bidder = fit_value_bidder(
        features,
        utilities,
        np.repeat(np.arange(3), 4),
        np.tile(np.arange(4), 3),
        hidden=8,
        epochs=2,
        batch_size=16,
        learning_rate=0.003,
        weight_decay=0.0001,
        seed=17,
    )
    original = predict_value_bids(bidder, features)
    permutation = np.array([2, 0, 1])
    permuted = predict_value_bids(
        bidder, local_bidder_features(moments[:, permutation], logp[:, permutation], np.linspace(0, 1, 12))
    )
    np.testing.assert_allclose(permuted, original[:, permutation], atol=1e-7)

    poisoned = moments.copy()
    poisoned[:, 1] += 99
    rebuilt = local_bidder_features(poisoned, logp, np.linspace(0, 1, 12))
    np.testing.assert_array_equal(features[:, 0], rebuilt[:, 0])


def test_counterfactual_utilities_match_exact_k1_fusion() -> None:
    tiny = np.log(np.asarray([
        [[0.7, 0.3], [0.4, 0.6], [0.8, 0.2]],
        [[0.2, 0.8], [0.6, 0.4], [0.3, 0.7]],
    ]))
    rich = np.log(np.asarray([
        [[0.9, 0.1], [0.5, 0.5], [0.2, 0.8]],
        [[0.1, 0.9], [0.8, 0.2], [0.6, 0.4]],
    ]))
    actions = counterfactual_action_log_probabilities(tiny, rich)
    labels = np.asarray([0, 1])
    utilities = true_action_utilities(actions, labels)
    assert utilities.shape == (2, 3)
    for window in range(2):
        for node in range(3):
            assert utilities[window, node] == pytest.approx(actions[window, node, labels[window]])


def test_alignment_shift_never_crosses_segments() -> None:
    actions = np.asarray([0, 1, 2, 2, 0, 1], dtype=np.int8)
    segments = np.asarray([10, 10, 10, 11, 11, 12])
    shifted = _shift_within_segments(actions, segments)
    assert shifted.tolist() == [2, 0, 1, 0, 2, 1]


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
    assert payload["forbidden_subjects"] == [7, 8, 9, 10]
    assert payload["writes_output"] is False
    assert output.exists() is False
