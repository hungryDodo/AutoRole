from __future__ import annotations

from dataclasses import replace

import numpy as np

import autorole.train.opportunity_pair_interaction_gate as gate
from autorole.train.opportunity_information_model import ML_BOTH_ARMS_CLASS_CODES, reporter_pairs
from autorole.train.opportunity_information_prepare import OpportunityTrainRun, RUN_NAMES
from autorole.train.opportunity_pair_interaction_model import (
    EMBEDDING_DIM,
    LocalEmbeddingModel,
    StaticAnchoredBilinearModel,
    interaction_from_unique_parameters,
)
from autorole.train.opportunity_residual_model import PairBias
from autorole.train.opportunity_selector_model import BID_FEATURE_DIM


def _record() -> OpportunityTrainRun:
    steps = 32 + 64 * len(ML_BOTH_ARMS_CLASS_CODES)
    rng = np.random.default_rng(17)
    labels = np.repeat(np.asarray(ML_BOTH_ARMS_CLASS_CODES), 64)
    return OpportunityTrainRun(
        subject=1,
        run_name=RUN_NAMES[0],
        values=rng.normal(size=(steps, 5, 13)),
        mask=np.ones((steps, 5, 13)),
        labels=np.concatenate((np.zeros(32, dtype=np.int64), labels)),
        source_sha256="a" * 64,
    )


def test_g1_embedding_parameter_count_and_vectorized_edgewise_parity() -> None:
    assert BID_FEATURE_DIM * EMBEDDING_DIM == 124
    rng = np.random.default_rng(29)
    record = _record()
    endpoints = gate.actor_pair_endpoint_features(record, feature_kind="local")
    for _ in range(12):
        model = StaticAnchoredBilinearModel(
            PairBias(rng.normal(size=(5, 6))),
            LocalEmbeddingModel(rng.normal(size=(BID_FEATURE_DIM, EMBEDDING_DIM))),
            interaction_from_unique_parameters(rng.normal(size=(5, 3))),
        )
        vectorized = gate.bilinear_pair_indices(endpoints, model)
        edgewise = np.empty_like(vectorized)
        for window in range(len(endpoints)):
            for target in range(5):
                features = {
                    reporter: endpoints[window, target, pair_index, endpoint]
                    for pair_index, pair in enumerate(reporter_pairs(target))
                    for endpoint, reporter in enumerate(pair)
                }
                edgewise[window, target] = reporter_pairs(target).index(
                    model.select(features, target=target)
                )
        np.testing.assert_array_equal(vectorized, edgewise)


def test_g1_target_current_isolation_and_reporter_current_sensitivity() -> None:
    record = _record()
    weights = np.zeros((BID_FEATURE_DIM, EMBEDDING_DIM))
    weights[0, 0] = 1.0
    interaction = np.zeros((5, 3))
    interaction[:, 0] = 1.0
    model = StaticAnchoredBilinearModel(
        PairBias(np.zeros((5, 6))),
        LocalEmbeddingModel(weights),
        interaction_from_unique_parameters(interaction),
    )
    before = gate.actor_bilinear_pair_indices(record, model, feature_kind="local")
    target_values = record.values.copy()
    target_values[32:, 3] += 100_000.0
    target_changed = gate.actor_bilinear_pair_indices(
        replace(record, values=target_values), model, feature_kind="local"
    )
    np.testing.assert_array_equal(before[:, 3], target_changed[:, 3])

    reporter_values = record.values.copy()
    reporter_values[32:, 0] += 100_000.0
    reporter_changed = gate.actor_bilinear_pair_indices(
        replace(record, values=reporter_values), model, feature_kind="local"
    )
    assert np.any(before[:, 3] != reporter_changed[:, 3])
