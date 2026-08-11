from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest
import yaml

from autorole.train.opportunity_information_model import reporter_pairs
from autorole.train.opportunity_pair_interaction_model import (
    EMBEDDING_DIM,
    INTERACTION_SHAPE,
    INTERACTION_UNIQUE_CONSTANT_COUNT,
    LocalEmbeddingModel,
    StaticAnchoredBilinearModel,
    SymmetricBilinearInteraction,
    embed_reporters,
    interaction_from_unique_parameters,
    permute_interaction_targets,
    score_bilinear_pairs,
    symmetric_pair_design,
)
from autorole.train.opportunity_pair_interaction_fit import (
    FROZEN_BILINEAR_FIT_PROTOCOL,
    fit_protocol_sha256,
)
from autorole.train.opportunity_residual_model import (
    PairBias,
    bias_from_static_pairs,
    permute_pair_bias,
)
from autorole.train.opportunity_selector_model import (
    BID_FEATURE_DIM,
    REPORTER_ID_SLICE,
    SUMMARY_SLICE,
    TARGET_ID_SLICE,
    build_identity_only_bid_feature,
)


def _features(target: int) -> dict[int, np.ndarray]:
    rows = {}
    for reporter in range(5):
        if reporter == target:
            continue
        row = build_identity_only_bid_feature(target=target, reporter=reporter)
        row[SUMMARY_SLICE.start] = reporter + 1.0
        rows[reporter] = row
    return rows


def _static_pairs() -> dict[int, tuple[int, int]]:
    return {target: reporter_pairs(target)[-1] for target in range(5)}


def _first_coordinate_model() -> LocalEmbeddingModel:
    weights = np.zeros((BID_FEATURE_DIM, EMBEDDING_DIM), dtype=np.float64)
    weights[SUMMARY_SLICE.start, 0] = 1.0
    return LocalEmbeddingModel(weights)


def _first_coordinate_interaction() -> SymmetricBilinearInteraction:
    unique = np.zeros((5, 3), dtype=np.float64)
    unique[:, 0] = 1.0
    return interaction_from_unique_parameters(unique)


def test_bilinear_pair_scores_express_nonadditive_synergy() -> None:
    target = 4
    embeddings = {
        reporter: np.asarray((float(reporter + 1), 0.0))
        for reporter in range(4)
    }
    scored = score_bilinear_pairs(
        embeddings,
        PairBias(np.zeros((5, 6))),
        _first_coordinate_interaction(),
        target=target,
    )
    expected = np.asarray(
        [embeddings[left][0] * embeddings[right][0] for left, right in scored.pairs]
    )
    np.testing.assert_array_equal(scored.scores, expected)
    assert scored.best_pair() == (2, 3)

    additive_design = np.zeros((6, 4), dtype=np.float64)
    for row, (left, right) in enumerate(scored.pairs):
        additive_design[row, left] = 1.0
        additive_design[row, right] = 1.0
    fitted = additive_design @ np.linalg.lstsq(
        additive_design, expected, rcond=None
    )[0]
    assert np.max(np.abs(fitted - expected)) > 0.5


def test_zero_interaction_exactly_reproduces_static_pair_bias() -> None:
    static = _static_pairs()
    zero = SymmetricBilinearInteraction(np.zeros(INTERACTION_SHAPE))
    model = StaticAnchoredBilinearModel(
        pair_bias=bias_from_static_pairs(static),
        embedding_model=_first_coordinate_model(),
        interaction=zero,
    )
    assert INTERACTION_SHAPE == (5, 2, 2)
    assert INTERACTION_UNIQUE_CONSTANT_COUNT == 15
    for target in range(5):
        assert model.select(_features(target), target=target) == static[target]


def test_full_model_embeds_four_local_rows_and_scores_all_six_pairs() -> None:
    target = 4
    features = _features(target)
    embedding_model = _first_coordinate_model()
    embeddings = embed_reporters(embedding_model, features, target=target)
    assert tuple(embeddings) == (0, 1, 2, 3)
    for reporter, embedding in embeddings.items():
        np.testing.assert_array_equal(embedding, [reporter + 1.0, 0.0])

    model = StaticAnchoredBilinearModel(
        pair_bias=PairBias(np.zeros((5, 6))),
        embedding_model=embedding_model,
        interaction=_first_coordinate_interaction(),
    )
    scored = model.score(features, target=target)
    assert scored.pairs == reporter_pairs(target)
    assert len(scored.scores) == 6
    assert model.select(features, target=target) == (2, 3)


def test_symmetric_design_matches_matrix_score_and_is_order_invariant() -> None:
    left = np.asarray([[1.0, 2.0], [-3.0, 4.0]])
    right = np.asarray([[5.0, 6.0], [7.0, -8.0]])
    parameters = np.asarray([2.0, -0.5, 3.0])
    matrix = np.asarray([[2.0, -0.5], [-0.5, 3.0]])
    forward = symmetric_pair_design(left, right) @ parameters
    reverse = symmetric_pair_design(right, left) @ parameters
    expected = np.asarray([left[i] @ matrix @ right[i] for i in range(2)])
    np.testing.assert_array_equal(forward, expected)
    np.testing.assert_array_equal(reverse, expected)


def test_actor_path_rejects_relabelled_or_nonfinite_local_features() -> None:
    features = _features(2)
    relabelled = {key: value.copy() for key, value in features.items()}
    relabelled[0][TARGET_ID_SLICE] = [0, 0, 0, 1, 0]
    with pytest.raises(ValueError, match="target identity"):
        embed_reporters(_first_coordinate_model(), relabelled, target=2)

    relabelled = {key: value.copy() for key, value in features.items()}
    relabelled[0][REPORTER_ID_SLICE] = [0, 1, 0, 0, 0]
    with pytest.raises(ValueError, match="reporter identity"):
        embed_reporters(_first_coordinate_model(), relabelled, target=2)

    nonfinite = {key: value.copy() for key, value in features.items()}
    nonfinite[0][0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        embed_reporters(_first_coordinate_model(), nonfinite, target=2)


def test_invalid_embedding_and_interaction_contracts_fail_closed() -> None:
    with pytest.raises(ValueError, match="shape"):
        LocalEmbeddingModel(np.zeros((BID_FEATURE_DIM, 3)))
    bad_weights = np.zeros((BID_FEATURE_DIM, EMBEDDING_DIM))
    bad_weights[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        LocalEmbeddingModel(bad_weights)
    with pytest.raises(ValueError, match="shape"):
        SymmetricBilinearInteraction(np.zeros((5, 2, 3)))
    asymmetric = np.zeros(INTERACTION_SHAPE)
    asymmetric[0, 0, 1] = 1.0
    with pytest.raises(ValueError, match="symmetric"):
        SymmetricBilinearInteraction(asymmetric)


def test_node_permutation_moves_target_bias_interaction_and_pair_together() -> None:
    permutation = {0: 2, 1: 4, 2: 0, 3: 1, 4: 3}
    target = 0
    embeddings = {
        reporter: np.asarray((reporter + 1.0, 1.0 - reporter))
        for reporter in range(5)
        if reporter != target
    }
    bias = bias_from_static_pairs(_static_pairs())
    interaction = interaction_from_unique_parameters(
        np.arange(15, dtype=np.float64).reshape(5, 3) / 10
    )
    original = score_bilinear_pairs(embeddings, bias, interaction, target=target)

    moved_embeddings = {
        permutation[reporter]: values for reporter, values in embeddings.items()
    }
    moved = score_bilinear_pairs(
        moved_embeddings,
        permute_pair_bias(bias, permutation),
        permute_interaction_targets(interaction, permutation),
        target=permutation[target],
    )
    expected = {
        tuple(sorted((permutation[left], permutation[right]))): score
        for (left, right), score in zip(original.pairs, original.scores, strict=True)
    }
    assert dict(zip(moved.pairs, moved.scores, strict=True)) == expected
    assert moved.best_pair() == tuple(
        sorted(permutation[node] for node in original.best_pair())
    )


def test_execution_api_has_no_teacher_or_target_current_inputs() -> None:
    actor_callables = (
        embed_reporters,
        score_bilinear_pairs,
        StaticAnchoredBilinearModel.score,
        StaticAnchoredBilinearModel.select,
    )
    forbidden = {
        "label",
        "labels",
        "target_current",
        "target_values",
        "target_mask",
        "pair_losses",
        "counterfactual",
        "oracle_pair",
    }
    for function in actor_callables:
        assert forbidden.isdisjoint(inspect.signature(function).parameters)


def test_design_contract_has_no_execution_or_held_subject_authority() -> None:
    path = Path("configs/experiments/opportunity_pair_interaction_gate_v3.yaml")
    contract = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert contract["selector"]["embedding_dim"] == 2
    assert contract["selector"]["interaction_matrix_shape"] == [5, 2, 2]
    assert contract["budget"]["task_dependent_bid_scalars_per_window"] == 8
    assert contract["budget"]["communication_equal_to_v1_v2"] is False
    assert contract["source"]["validation_subject_s3_reuse"] == "forbidden"
    assert contract["source"]["reserved_final_test_subjects"] == [4]
    assert contract["source"]["held_out_test_consulted"] is False
    assert contract["training"]["state"] == (
        "deterministic_fit_protocol_frozen_no_s1_s2_execution_authority"
    )
    protocol = contract["training"]["fit_protocol"]
    assert protocol["canonical_sha256"] == fit_protocol_sha256(
        FROZEN_BILINEAR_FIT_PROTOCOL
    )
    assert protocol["epochs"] == 8
    assert protocol["batch_size"] == 4096
    assert contract["training"]["seed_or_dimension_sweep"] == "forbidden"
    assert contract["binding"]["execute_authorized"] is False
    assert contract["claims"]["local_observation_selector_feasibility"] is False
