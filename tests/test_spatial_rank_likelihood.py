from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from autorole.data.spatial_rank_likelihood import (
    RankLikelihoodSpec,
    average_tie_ranks,
    fit_rank_likelihood,
    rank_likelihood_costs,
    weighted_grid_prediction,
)


COORDINATES = np.asarray([(x, y) for x in range(3) for y in range(3)], dtype=np.float64)


def _radial_rows(targets: np.ndarray) -> np.ndarray:
    return np.asarray([
        4.0 - np.linalg.norm(COORDINATES - COORDINATES[target], axis=1)
        for target in targets
    ])


def test_average_tie_ranks_do_not_break_ties_by_node_id() -> None:
    ranks = average_tie_ranks(np.asarray([0.0, 0.0, 1.0, 2.0, 2.0]))
    assert ranks.tolist() == [0.125, 0.125, 0.5, 0.875, 0.875]


@pytest.mark.parametrize("node_bias", [False, True])
def test_rank_distance_model_predicts_unseen_source_cells(node_bias: bool) -> None:
    train_targets = np.asarray([0, 0, 2, 2, 6, 6, 8, 8])
    model = fit_rank_likelihood(
        _radial_rows(train_targets),
        train_targets,
        COORDINATES,
        RankLikelihoodSpec(polynomial_degree=2, node_bias=node_bias),
    )
    for target in (1, 3, 4, 5, 7):
        costs = rank_likelihood_costs(model, _radial_rows(np.asarray([target]))[0])
        assert int(np.argmin(costs)) == target
    assert len(model.model_sha256) == 64


def test_partial_observation_and_trim_are_finite_and_deterministic() -> None:
    targets = np.asarray([0, 2, 6, 8])
    model = fit_rank_likelihood(
        _radial_rows(targets), targets, COORDINATES,
        RankLikelihoodSpec(polynomial_degree=1, trim_fraction=0.2),
    )
    nodes = np.asarray([0, 1, 3, 4, 8])
    values = _radial_rows(np.asarray([4]))[0, nodes]
    left = rank_likelihood_costs(model, values, observed_nodes=nodes)
    right = rank_likelihood_costs(model, values, observed_nodes=nodes)
    assert np.array_equal(left, right)
    assert int(np.argmin(left)) == 4


def test_fit_mask_preserves_row_weight_and_missing_node_semantics() -> None:
    targets = np.asarray([0, 2, 6, 8])
    rows = _radial_rows(targets)
    mask = np.ones_like(rows, dtype=bool)
    mask[0, [1, 3]] = False
    mask[1, [0, 8]] = False
    model = fit_rank_likelihood(
        rows,
        targets,
        COORDINATES,
        RankLikelihoodSpec(polynomial_degree=2),
        observation_mask=mask,
    )
    assert model.fit_row_count == 4
    assert model.fit_observation_count == int(mask.sum())
    assert 0.0 <= model.fit_residual_mse <= 1.0
    with pytest.raises(ValueError, match="observation mask"):
        fit_rank_likelihood(
            rows,
            targets,
            COORDINATES,
            RankLikelihoodSpec(),
            observation_mask=np.zeros_like(mask),
        )


def test_model_identity_and_validation_bind_effective_spec() -> None:
    targets = np.asarray([0, 2, 6, 8])
    rows = _radial_rows(targets)
    plain = fit_rank_likelihood(
        rows, targets, COORDINATES, RankLikelihoodSpec(polynomial_degree=1)
    )
    biased = fit_rank_likelihood(
        rows, targets, COORDINATES, RankLikelihoodSpec(polynomial_degree=1, node_bias=True)
    )
    assert plain.model_sha256 != biased.model_sha256
    assert 0.0 <= plain.fit_residual_mse <= 1.0
    with pytest.raises(ValueError, match="observation"):
        rank_likelihood_costs(plain, rows[0, :1], observed_nodes=np.asarray([0]))
    with pytest.raises(ValueError, match="trim fraction"):
        replace(RankLikelihoodSpec(), trim_fraction=0.5)


def test_weighted_grid_prediction_uses_public_geometry_only() -> None:
    target = 7
    values = _radial_rows(np.asarray([target]))[0]
    assert weighted_grid_prediction(values, COORDINATES) == target
