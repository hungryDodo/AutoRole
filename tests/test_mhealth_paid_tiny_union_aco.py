from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest
import yaml

from autorole.train.mhealth_paid_tiny_union_aco import (
    fit_conditional_knn,
    paid_tiny_union_features,
    predict_conditional_utilities,
    validate_aco_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/mhealth_paid_tiny_union_aco_pilot.yaml"
RUNNER = ROOT / "scripts/data/run_mhealth_paid_tiny_union_aco.py"


def _config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def test_config_freezes_paid_information_and_nonadmitted_latency() -> None:
    config = validate_aco_config(_config())
    assert config["method"]["input"] == [
        "all_paid_tiny_log_probabilities", "public_window_phase"
    ]
    assert "current_activity_label" in config["method"]["forbidden_input"]
    assert "latency_not_yet_admitted" in config["decision"]["scope"]
    attacked = deepcopy(config)
    attacked["method"]["input"].append("raw_peer_moments")
    with pytest.raises(ValueError, match="information boundary"):
        validate_aco_config(attacked)


def test_paid_union_features_contain_only_logits_and_phase() -> None:
    values = np.arange(4 * 3 * 12, dtype=np.float64).reshape(4, 3, 12) / 10
    phase = np.asarray([0.0, 0.5, 2 / 3, 0.75])
    features = paid_tiny_union_features(values, phase)
    assert features.shape == (4, 37)
    np.testing.assert_array_equal(features[:, :36], values.reshape(4, 36))
    np.testing.assert_array_equal(features[:, -1], phase)


def test_conditional_knn_recovers_local_action_regions_without_query_labels() -> None:
    features = np.asarray([
        [-2.0, 0.0], [-1.8, 0.1], [0.0, 2.0], [0.1, 1.8], [2.0, 0.0], [1.8, -0.1]
    ])
    utilities = np.asarray([
        [3.0, 0.0, 0.0], [2.5, 0.0, 0.0],
        [0.0, 3.0, 0.0], [0.0, 2.5, 0.0],
        [0.0, 0.0, 3.0], [0.0, 0.0, 2.5],
    ])
    fitted = fit_conditional_knn(features, utilities, neighbors=2)
    prediction, distances = predict_conditional_utilities(
        fitted, np.asarray([[-1.9, 0.05], [0.05, 1.9], [1.9, -0.05]])
    )
    assert np.argmax(prediction, axis=1).tolist() == [0, 1, 2]
    assert np.all(distances >= 0)


def test_conditional_knn_is_deterministic_and_rejects_invalid_k() -> None:
    features = np.arange(30, dtype=np.float64).reshape(10, 3)
    utilities = np.column_stack((np.arange(10), -np.arange(10), np.ones(10)))
    with pytest.raises(ValueError, match="invalid"):
        fit_conditional_knn(features, utilities, neighbors=11)
    fitted = fit_conditional_knn(features, utilities, neighbors=3)
    first = predict_conditional_utilities(fitted, features[:2])
    second = predict_conditional_utilities(fitted, features[:2])
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])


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
    assert payload["neighbors"] == 64
    assert payload["forbidden_subjects"] == [7, 8, 9, 10]
    assert payload["writes_output"] is False
    assert output.exists() is False
