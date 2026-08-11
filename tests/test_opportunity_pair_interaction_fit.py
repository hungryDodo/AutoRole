from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from autorole.train.opportunity_information_model import reporter_pairs
from autorole.train.opportunity_pair_interaction_fit import (
    FROZEN_BILINEAR_FIT_PROTOCOL,
    PairInteractionTrainingRows,
    bilinear_objective_and_gradients,
    fit_static_anchored_bilinear,
)
from autorole.train.opportunity_pair_interaction_model import (
    interaction_from_unique_parameters,
)
from autorole.train.opportunity_residual_model import PairBias
from autorole.train.opportunity_selector_model import (
    BID_FEATURE_DIM,
    REPORTER_ID_SLICE,
    SUMMARY_SLICE,
    TARGET_ID_SLICE,
)


def _one_hot(index: int) -> np.ndarray:
    values = np.zeros(5, dtype=np.float64)
    values[index] = 1.0
    return values


def _synthetic_rows(
    *, count: int = 2_400, seed: int = 19, zero_target: bool = False
) -> PairInteractionTrainingRows:
    rng = np.random.default_rng(seed)
    left = np.zeros((count, BID_FEATURE_DIM), dtype=np.float64)
    right = np.zeros_like(left)
    targets = np.arange(count, dtype=np.int64) % 5
    left_ids = np.empty(count, dtype=np.int64)
    right_ids = np.empty(count, dtype=np.int64)
    for row, target in enumerate(targets):
        pair = reporter_pairs(int(target))[row % 6]
        left_ids[row], right_ids[row] = pair
        left[row, SUMMARY_SLICE][:6] = rng.normal(size=6)
        right[row, SUMMARY_SLICE][:6] = rng.normal(size=6)
        left[row, TARGET_ID_SLICE] = _one_hot(int(target))
        right[row, TARGET_ID_SLICE] = _one_hot(int(target))
        left[row, REPORTER_ID_SLICE] = _one_hot(pair[0])
        right[row, REPORTER_ID_SLICE] = _one_hot(pair[1])

    true_weights = np.zeros((BID_FEATURE_DIM, 2), dtype=np.float64)
    true_weights[0, 0] = 0.9
    true_weights[1, 0] = -0.4
    true_weights[2, 1] = 0.7
    true_weights[3, 1] = 0.5
    parameters = np.asarray(
        [[0.8 + 0.05 * target, -0.25, 0.55 - 0.03 * target] for target in range(5)]
    )
    matrices = interaction_from_unique_parameters(parameters).matrices
    left_embedding = left @ true_weights
    right_embedding = right @ true_weights
    utility = np.einsum(
        "ni,nij,nj->n",
        left_embedding,
        matrices[targets],
        right_embedding,
    )
    if zero_target:
        utility.fill(0.0)
    return PairInteractionTrainingRows(
        left_features=left,
        right_features=right,
        target_nodes=targets,
        left_reporters=left_ids,
        right_reporters=right_ids,
        residual_utility=utility,
        sample_weights=0.75 + 0.5 * rng.random(count),
    )


def test_bilinear_gradients_match_finite_differences() -> None:
    rows = _synthetic_rows(count=30)
    rng = np.random.default_rng(7)
    weights = rng.normal(scale=0.1, size=(BID_FEATURE_DIM, 2))
    parameters = rng.normal(scale=0.1, size=(5, 3))
    loss, grad_weights, grad_parameters = bilinear_objective_and_gradients(
        rows,
        weights,
        parameters,
        embedding_l2=2e-4,
        interaction_l2=3e-4,
    )
    assert np.isfinite(loss)
    epsilon = 1e-6
    for row, column in ((0, 0), (3, 1), (60, 0)):
        plus = weights.copy()
        minus = weights.copy()
        plus[row, column] += epsilon
        minus[row, column] -= epsilon
        plus_loss = bilinear_objective_and_gradients(
            rows, plus, parameters, embedding_l2=2e-4, interaction_l2=3e-4
        )[0]
        minus_loss = bilinear_objective_and_gradients(
            rows, minus, parameters, embedding_l2=2e-4, interaction_l2=3e-4
        )[0]
        assert grad_weights[row, column] == pytest.approx(
            (plus_loss - minus_loss) / (2 * epsilon), rel=2e-5, abs=2e-7
        )
    for target, column in ((0, 0), (2, 1), (4, 2)):
        plus = parameters.copy()
        minus = parameters.copy()
        plus[target, column] += epsilon
        minus[target, column] -= epsilon
        plus_loss = bilinear_objective_and_gradients(
            rows, weights, plus, embedding_l2=2e-4, interaction_l2=3e-4
        )[0]
        minus_loss = bilinear_objective_and_gradients(
            rows, weights, minus, embedding_l2=2e-4, interaction_l2=3e-4
        )[0]
        assert grad_parameters[target, column] == pytest.approx(
            (plus_loss - minus_loss) / (2 * epsilon), rel=2e-5, abs=2e-7
        )


def test_frozen_fit_is_deterministic_and_recovers_synthetic_interaction() -> None:
    rows = _synthetic_rows()
    bias = PairBias(np.zeros((5, 6), dtype=np.float64))
    first = fit_static_anchored_bilinear(rows, bias)
    second = fit_static_anchored_bilinear(rows, bias)
    np.testing.assert_array_equal(
        first.model.embedding_model.weights,
        second.model.embedding_model.weights,
    )
    np.testing.assert_array_equal(
        first.model.interaction.matrices,
        second.model.interaction.matrices,
    )
    assert first.diagnostics == second.diagnostics
    assert first.diagnostics.best_weighted_mse < 0.20 * first.diagnostics.zero_weighted_mse
    assert first.diagnostics.selected_stage != "zero_interaction"
    assert first.diagnostics.optimizer_updates > 0


def test_zero_residual_falls_back_to_exact_static_anchor() -> None:
    rows = _synthetic_rows(zero_target=True)
    bias_values = np.arange(30, dtype=np.float64).reshape(5, 6) / 100.0
    result = fit_static_anchored_bilinear(rows, PairBias(bias_values))
    np.testing.assert_array_equal(
        result.model.embedding_model.weights,
        np.zeros((BID_FEATURE_DIM, 2)),
    )
    np.testing.assert_array_equal(
        result.model.interaction.matrices,
        np.zeros((5, 2, 2)),
    )
    assert result.diagnostics.selected_stage == "zero_interaction"
    for target in range(5):
        features = {}
        for reporter in range(5):
            if reporter == target:
                continue
            row = np.zeros(BID_FEATURE_DIM, dtype=np.float64)
            row[TARGET_ID_SLICE] = _one_hot(target)
            row[REPORTER_ID_SLICE] = _one_hot(reporter)
            features[reporter] = row
        assert result.model.select(features, target=target) == reporter_pairs(target)[-1]


def test_fit_rejects_protocol_or_actor_identity_drift() -> None:
    rows = _synthetic_rows(count=60)
    bias = PairBias(np.zeros((5, 6), dtype=np.float64))
    with pytest.raises(ValueError, match="protocol is frozen"):
        fit_static_anchored_bilinear(
            rows,
            bias,
            protocol=replace(FROZEN_BILINEAR_FIT_PROTOCOL, epochs=9),
        )

    bad_target = rows.left_features.copy()
    bad_target[0, TARGET_ID_SLICE] = _one_hot((int(rows.target_nodes[0]) + 1) % 5)
    with pytest.raises(ValueError, match="target identity"):
        PairInteractionTrainingRows(
            left_features=bad_target,
            right_features=rows.right_features,
            target_nodes=rows.target_nodes,
            left_reporters=rows.left_reporters,
            right_reporters=rows.right_reporters,
            residual_utility=rows.residual_utility,
            sample_weights=rows.sample_weights,
        )

    with pytest.raises(ValueError, match="canonical reporter pair"):
        PairInteractionTrainingRows(
            left_features=rows.right_features,
            right_features=rows.left_features,
            target_nodes=rows.target_nodes,
            left_reporters=rows.right_reporters,
            right_reporters=rows.left_reporters,
            residual_utility=rows.residual_utility,
            sample_weights=rows.sample_weights,
        )
