from __future__ import annotations

from copy import deepcopy
import importlib
import importlib.util
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest
import yaml

from autorole.train.opportunity_recurrent_acquisition import (
    load_recurrent_config,
    recurrent_anchor_features,
    validate_recurrent_config,
)
from autorole.train.opportunity_recurrent_loss_model import (
    LossSequence,
    fit_recurrent_loss_model,
    predict_recurrent_losses,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/opportunity_recurrent_acquisition_conditioned_loss.yaml"
RUNNER = ROOT / "scripts/data/run_opportunity_recurrent_acquisition.py"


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


class _Record:
    def __init__(self) -> None:
        generator = np.random.default_rng(17)
        self.values = generator.normal(size=(224, 5, 13))
        self.mask = np.ones((224, 5, 13), dtype=np.float64)


class _API:
    summarize_segment = staticmethod(_summarize)
    window_starts_for_run = staticmethod(lambda steps: (32, 96, 160))


def test_config_freezes_recurrent_information_cut_and_indexed_control() -> None:
    config, raw = load_recurrent_config(CONFIG)
    assert raw == CONFIG.read_bytes()
    assert config["method"]["hidden_size"] == 16
    assert config["method"]["initialization_seeds"] == [9701, 9719, 9733]
    assert config["controls"]["whole_arms"][-1] == "indexed_bilinear_clock"
    assert "held_outer_run_training_rows" in config["method"]["forbidden_input"]


@pytest.mark.parametrize(
    "section,field,value,match",
    [
        ("method", "hidden_size", 64, "method"),
        ("method", "forbidden_input", [], "method"),
        ("indexed_controls", "pair_replay_sha256", "0" * 64, "indexed"),
        ("gate", "minimum_candidate_relative_gain", 0.0, "gate"),
        ("information_boundary", "deployment_claim", True, "boundary"),
    ],
)
def test_config_rejects_post_result_mutation(
    section: str, field: str, value, match: str
) -> None:
    config = deepcopy(_config())
    config[section][field] = value
    with pytest.raises(ValueError, match=match):
        validate_recurrent_config(config)


def test_recurrent_feature_uses_paid_anchor_and_past_target_but_not_unacquired_peer() -> None:
    record = _Record()
    original = recurrent_anchor_features(record, target=0, anchor=1, api=_API)
    assert original[:, -2].tolist() == [0.0, 0.5, 1.0]
    peer = _Record()
    peer.values = record.values.copy()
    peer.mask = record.mask.copy()
    peer.values[:, 2] += 10000
    np.testing.assert_array_equal(
        original, recurrent_anchor_features(peer, target=0, anchor=1, api=_API)
    )
    future = _Record()
    future.values = record.values.copy()
    future.mask = record.mask.copy()
    future.values[96:, 1] += 10000
    changed = recurrent_anchor_features(future, target=0, anchor=1, api=_API)
    np.testing.assert_array_equal(original[0], changed[0])
    assert not np.array_equal(original[1:], changed[1:])


def _sequence(seed: int, length: int = 32) -> LossSequence:
    generator = np.random.default_rng(seed)
    features = generator.normal(size=(length, 6))
    state = np.cumsum(features[:, 0])
    best = (state > 0).astype(int)
    losses = np.ones((length, 3), dtype=np.float64)
    losses[np.arange(length), best] = 0.0
    return LossSequence(features, losses, np.ones(length))


def test_recurrent_model_is_deterministic_and_reset_changes_predictions() -> None:
    rows = tuple(_sequence(seed) for seed in range(4))
    kwargs = dict(
        feature_dim=6, hidden_size=16, seed=9701, epochs=60,
        learning_rate=0.003, weight_decay=0.0001, gradient_clip_norm=1.0,
    )
    left = fit_recurrent_loss_model(rows, **kwargs)
    right = fit_recurrent_loss_model(rows, **kwargs)
    assert left.model_sha256 == right.model_sha256
    recurrent = predict_recurrent_losses(left, rows[0].features)
    reset = predict_recurrent_losses(left, rows[0].features, reset_each_step=True)
    assert recurrent.shape == reset.shape == (32, 3)
    assert not np.array_equal(recurrent, reset)


def test_recurrent_model_rejects_nonfinite_or_recipe_mutation() -> None:
    row = _sequence(1)
    broken = LossSequence(row.features.copy(), row.losses, row.sample_weights)
    broken.features[0, 0] = np.nan
    with pytest.raises(ValueError, match="sequence"):
        fit_recurrent_loss_model(
            (broken,), feature_dim=6, hidden_size=16, seed=9701, epochs=60,
            learning_rate=0.003, weight_decay=0.0001, gradient_clip_norm=1.0,
        )
    with pytest.raises(ValueError, match="recipe"):
        fit_recurrent_loss_model(
            (row,), feature_dim=6, hidden_size=32, seed=9701, epochs=60,
            learning_rate=0.003, weight_decay=0.0001, gradient_clip_norm=1.0,
        )


def test_dry_run_is_data_and_write_free(tmp_path: Path) -> None:
    output = tmp_path / "must-not-exist.json"
    completed = subprocess.run(
        [
            str(ROOT / ".venv/bin/python"), str(RUNNER), "--dry-run",
            "--data-root", str(tmp_path / "missing"), "--output-json", str(output),
        ],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["ready"] is True
    assert payload["hidden_size"] == 16
    assert payload["forbidden_subjects"] == [3, 4]
    assert payload["writes_output"] is False and not output.exists()


def test_runner_exposes_historical_modules_after_current_package_import(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("_recurrent_runner_import_test", RUNNER)
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    destination = tmp_path / "historical"
    destination.mkdir()
    commit = _config()["historical_core"]["commit"]
    runner._extract_commit(commit, destination)
    before = set(__import__("sys").modules)
    try:
        with runner._historical_package_paths(destination):
            module = importlib.import_module("autorole.train.opportunity_information_model")
            assert Path(module.__file__).is_relative_to(destination)
    finally:
        for name in set(__import__("sys").modules) - before:
            module = __import__("sys").modules.get(name)
            path = getattr(module, "__file__", None)
            if path is not None and Path(path).is_relative_to(destination):
                __import__("sys").modules.pop(name, None)
