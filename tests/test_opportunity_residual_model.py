from __future__ import annotations

import inspect

import numpy as np
import pytest

from autorole.train.opportunity_information_model import reporter_pairs
from autorole.train.opportunity_residual_model import (
    EDGE_EVALUATIONS_PER_TARGET,
    PAIR_BIAS_CONSTANT_COUNT,
    PAIR_BIAS_SHAPE,
    PairBias,
    StaticAnchoredResidualModel,
    bias_from_static_pairs,
    permute_pair_bias,
    residual_training_targets,
    score_residual_pairs,
)
from autorole.train.opportunity_selector_model import (
    BID_FEATURE_DIM,
    REPORTER_ID_SLICE,
    ScalarBidderModel,
    build_clock_only_bid_feature,
    build_identity_only_bid_feature,
)


def _static_pairs() -> dict[int, tuple[int, int]]:
    return {target: reporter_pairs(target)[-1] for target in range(5)}


def _features(target: int, *, clock: bool = False) -> dict[int, np.ndarray]:
    return {
        reporter: (
            build_clock_only_bid_feature(
                target=target, reporter=reporter, window_index=7
            )
            if clock
            else build_identity_only_bid_feature(target=target, reporter=reporter)
        )
        for reporter in range(5)
        if reporter != target
    }


def test_static_bias_has_30_constants_and_zero_residual_exactly_selects_static() -> None:
    static = _static_pairs()
    bias = bias_from_static_pairs(static)
    model = StaticAnchoredResidualModel(
        pair_bias=bias,
        residual_bidder=ScalarBidderModel(np.zeros(BID_FEATURE_DIM)),
    )
    assert PAIR_BIAS_SHAPE == (5, 6)
    assert PAIR_BIAS_CONSTANT_COUNT == 30
    assert bias.values.size == PAIR_BIAS_CONSTANT_COUNT
    for target in range(5):
        scored = model.score(_features(target), target=target)
        assert len(scored.pairs) == EDGE_EVALUATIONS_PER_TARGET == 6
        assert scored.best_pair() == static[target]
        assert model.select(_features(target), target=target) == static[target]


def test_all_pair_scores_are_bias_plus_two_bids_and_bias_can_flip_top2() -> None:
    target = 2
    bids = {0: 4.0, 1: 3.0, 3: 1.0, 4: 0.0}
    empty = PairBias(np.zeros(PAIR_BIAS_SHAPE))
    baseline = score_residual_pairs(bids, empty, target=target)
    assert baseline.best_pair() == (0, 1)
    for index, (left, right) in enumerate(baseline.pairs):
        assert baseline.scores[index] == bids[left] + bids[right]

    values = np.zeros(PAIR_BIAS_SHAPE)
    flip = reporter_pairs(target).index((3, 4))
    values[target, flip] = 10.0
    changed = score_residual_pairs(bids, PairBias(values), target=target)
    assert changed.best_pair() == (3, 4)
    assert changed.scores[flip] == 11.0


def test_residual_training_target_is_explicit_original_utility_minus_bias() -> None:
    values = np.arange(30, dtype=np.float64).reshape(PAIR_BIAS_SHAPE) / 10
    bias = PairBias(values)
    original = np.arange(18, dtype=np.float64).reshape(3, 6)
    actual = residual_training_targets(original, bias, target=3)
    np.testing.assert_array_equal(actual, original - values[3])


def test_shape_nan_fractional_and_invalid_reporter_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="shape"):
        PairBias(np.zeros((5, 5)))
    invalid = np.zeros(PAIR_BIAS_SHAPE)
    invalid[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        PairBias(invalid)
    static = _static_pairs()
    static[0] = (1.5, 2)  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="integer"):
        bias_from_static_pairs(static)
    with pytest.raises(ValueError, match="finite"):
        score_residual_pairs(
            {1: 0.0, 2: 0.0, 3: np.nan, 4: 0.0},
            PairBias(np.zeros(PAIR_BIAS_SHAPE)),
            target=0,
        )
    with pytest.raises(ValueError, match="exactly four"):
        score_residual_pairs(
            {1: 0.0}, PairBias(np.zeros(PAIR_BIAS_SHAPE)), target=0
        )


def test_pair_score_ties_use_canonical_lexicographic_pair() -> None:
    bias = PairBias(np.zeros(PAIR_BIAS_SHAPE))
    scored = score_residual_pairs(
        {4: 0.0, 3: 0.0, 1: 0.0, 0: 0.0}, bias, target=2
    )
    assert scored.best_pair() == reporter_pairs(2)[0] == (0, 1)


def test_node_permutation_is_equivariant_when_bias_and_bids_are_permuted() -> None:
    permutation = {0: 2, 1: 4, 2: 0, 3: 1, 4: 3}
    target = 0
    static = _static_pairs()
    bias = bias_from_static_pairs(static)
    bids = {1: 0.2, 2: 0.7, 3: -0.1, 4: 0.4}
    original = score_residual_pairs(bids, bias, target=target)

    moved_bias = permute_pair_bias(bias, permutation)
    moved_bids = {permutation[node]: value for node, value in bids.items()}
    moved = score_residual_pairs(
        moved_bids, moved_bias, target=permutation[target]
    )
    mapped_scores = {
        tuple(sorted((permutation[left], permutation[right]))): score
        for (left, right), score in zip(original.pairs, original.scores, strict=True)
    }
    assert {
        pair: score for pair, score in zip(moved.pairs, moved.scores, strict=True)
    } == mapped_scores
    assert moved.best_pair() == tuple(
        sorted(permutation[node] for node in original.best_pair())
    )


def test_same_residual_model_accepts_identity_or_clock_actor_features_only() -> None:
    weights = np.zeros(BID_FEATURE_DIM)
    weights[REPORTER_ID_SLICE] = np.arange(5)
    model = StaticAnchoredResidualModel(
        pair_bias=PairBias(np.zeros(PAIR_BIAS_SHAPE)),
        residual_bidder=ScalarBidderModel(weights),
    )
    assert model.select(_features(2), target=2) == (3, 4)
    assert model.select(_features(2, clock=True), target=2) == (3, 4)

    actor_callables = (
        score_residual_pairs,
        StaticAnchoredResidualModel.score,
        StaticAnchoredResidualModel.select,
    )
    forbidden = {
        "label",
        "labels",
        "target_current",
        "target_values",
        "pair_losses",
        "counterfactual",
    }
    for function in actor_callables:
        assert forbidden.isdisjoint(inspect.signature(function).parameters)
