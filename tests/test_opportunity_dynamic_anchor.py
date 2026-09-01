from __future__ import annotations

from copy import deepcopy
import itertools
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest
import yaml

from autorole.train.opportunity_dynamic_anchor import (
    GLOBAL_FEATURE_DIM,
    _oracle_pairs_for_anchors,
    candidate_anchors,
    global_prior_features,
    load_dynamic_anchor_config,
    validate_dynamic_anchor_config,
)
from autorole.train.opportunity_dynamic_anchor_model import (
    AnchorRiskSequence,
    fit_anchor_risk_model,
    predict_anchor_risks,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/opportunity_causal_global_dynamic_anchor.yaml"
RUNNER = ROOT / "scripts/data/run_opportunity_dynamic_anchor.py"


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
        generator = np.random.default_rng(29)
        self.values = generator.normal(size=(224, 5, 13))
        self.mask = np.ones((224, 5, 13), dtype=np.float64)


class _FeatureAPI:
    summarize_segment = staticmethod(_summarize)
    window_starts_for_run = staticmethod(lambda steps: (32, 96, 160))


class _PairAPI:
    @staticmethod
    def reporter_pairs(target: int):
        reporters = [node for node in range(5) if node != target]
        return tuple(itertools.combinations(reporters, 2))


def test_config_freezes_privileged_diagnostic_and_causal_first_cut() -> None:
    config, raw = load_dynamic_anchor_config(CONFIG)
    assert raw == CONFIG.read_bytes()
    assert config["information_boundary"]["admission_eligible"] is False
    assert config["information_boundary"]["causal_global_telemetry_accounted"] is False
    assert config["information_boundary"]["privileged_partner_oracle"] is True
    assert config["method"]["initialization_seeds"] == [9901, 9919, 9931]
    assert config["method"]["sequence_weighting"].startswith("equal_subject_run_target")
    assert config["decision"]["fail"] == "PIVOT_NATIVE_MISSINGNESS_FAULT_CEILING"


@pytest.mark.parametrize(
    "section,field,value,match",
    [
        ("method", "epochs", 400, "method"),
        ("method", "forbidden_input", [], "method"),
        ("prior_evidence", "recurrent_sha256", "0" * 64, "prior evidence"),
        ("gate", "minimum_candidate_relative_gain", 0.0, "gate"),
        ("information_boundary", "admission_eligible", True, "boundary"),
    ],
)
def test_config_rejects_post_result_mutation(
    section: str, field: str, value, match: str
) -> None:
    config = deepcopy(_config())
    config[section][field] = value
    with pytest.raises(ValueError, match=match):
        validate_dynamic_anchor_config(config)


def test_global_prior_features_use_all_prior_nodes_but_no_current_or_future() -> None:
    record = _Record()
    original = global_prior_features(record, target=0, api=_FeatureAPI)
    assert original.shape == (3, GLOBAL_FEATURE_DIM)
    assert original[:, -2].tolist() == [0.0, 0.5, 1.0]

    current = _Record()
    current.values = record.values.copy()
    current.mask = record.mask.copy()
    current.values[32:64] += 10000
    np.testing.assert_array_equal(
        original, global_prior_features(current, target=0, api=_FeatureAPI)
    )

    prior_peer = _Record()
    prior_peer.values = record.values.copy()
    prior_peer.mask = record.mask.copy()
    prior_peer.values[:32, 4] += 10000
    changed = global_prior_features(prior_peer, target=0, api=_FeatureAPI)
    assert not np.array_equal(original[0], changed[0])
    np.testing.assert_array_equal(original[1:], changed[1:])

    future = _Record()
    future.values = record.values.copy()
    future.mask = record.mask.copy()
    future.values[160:] += 10000
    np.testing.assert_array_equal(
        original, global_prior_features(future, target=0, api=_FeatureAPI)
    )


def _sequence(seed: int, length: int = 24) -> AnchorRiskSequence:
    generator = np.random.default_rng(seed)
    features = generator.normal(size=(length, 6))
    state = np.cumsum(features[:, 0])
    best = ((state > 0).astype(int) + (state > 2).astype(int)) % 4
    risks = np.ones((length, 4), dtype=np.float64)
    risks[np.arange(length), best] = 0.05
    return AnchorRiskSequence(features, risks, np.ones(length))


def test_dynamic_anchor_model_is_deterministic_and_recurrence_changes_output() -> None:
    rows = tuple(_sequence(seed) for seed in range(4))
    kwargs = dict(
        feature_dim=6, hidden_size=16, seed=9901, epochs=40,
        learning_rate=0.003, weight_decay=0.0001, gradient_clip_norm=1.0,
    )
    left = fit_anchor_risk_model(rows, **kwargs)
    right = fit_anchor_risk_model(rows, **kwargs)
    assert left.model_sha256 == right.model_sha256
    recurrent = predict_anchor_risks(left, rows[0].features)
    reset = predict_anchor_risks(left, rows[0].features, reset_each_step=True)
    assert recurrent.shape == reset.shape == (24, 4)
    assert not np.array_equal(recurrent, reset)


def test_dynamic_anchor_model_rejects_nonfinite_or_recipe_mutation() -> None:
    row = _sequence(2)
    broken = AnchorRiskSequence(row.features.copy(), row.risks, row.sample_weights)
    broken.features[0, 0] = np.inf
    with pytest.raises(ValueError, match="sequence"):
        fit_anchor_risk_model(
            (broken,), feature_dim=6, hidden_size=16, seed=9901, epochs=40,
            learning_rate=0.003, weight_decay=0.0001, gradient_clip_norm=1.0,
        )
    with pytest.raises(ValueError, match="recipe"):
        fit_anchor_risk_model(
            (row,), feature_dim=6, hidden_size=32, seed=9901, epochs=40,
            learning_rate=0.003, weight_decay=0.0001, gradient_clip_norm=1.0,
        )


def test_privileged_partner_join_respects_selected_anchor_and_current_minimum() -> None:
    generator = np.random.default_rng(7)
    losses = generator.uniform(size=(9, 5, 6))
    anchors = np.stack([
        np.resize(candidate_anchors(target), 9) for target in range(5)
    ], axis=1)
    pairs = _oracle_pairs_for_anchors(losses, anchors, _PairAPI)
    assert pairs.shape == anchors.shape
    for row in range(9):
        for target in range(5):
            allowed = np.asarray([
                index for index, pair in enumerate(_PairAPI.reporter_pairs(target))
                if int(anchors[row, target]) in pair
            ])
            assert pairs[row, target] in allowed
            assert losses[row, target, pairs[row, target]] == pytest.approx(
                losses[row, target, allowed].min()
            )
    broken = anchors.copy()
    broken[0, 0] = 0
    with pytest.raises(ValueError, match="invalid for target"):
        _oracle_pairs_for_anchors(losses, broken, _PairAPI)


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
    assert payload["admission_eligible"] is False
    assert payload["forbidden_subjects"] == [3, 4]
    assert payload["writes_output"] is False and not output.exists()
