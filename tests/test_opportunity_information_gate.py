from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from autorole.train.opportunity_information_gate import (
    OpportunityInformationConfig,
    OpportunityValidationRun,
    run_opportunity_information_gate,
)
from autorole.train.opportunity_information_model import (
    FEATURE_DIM,
    ML_BOTH_ARMS_CLASS_CODES,
    WeightedRidgeModel,
    reporter_pairs,
)


def _fixture() -> tuple[
    list[OpportunityValidationRun],
    WeightedRidgeModel,
    dict[int, tuple[int, int]],
    dict[int, float],
]:
    rng = np.random.default_rng(37)
    run_names = ("ADL1", "ADL2", "ADL3", "ADL4", "ADL5", "Drill")
    runs = []
    for rank, name in enumerate(run_names):
        values = rng.standard_normal((160, 5, 13))
        mask = (rng.random(values.shape) > 0.05).astype(np.float64)
        labels = np.full(160, ML_BOTH_ARMS_CLASS_CODES[rank], dtype=np.int64)
        labels[96:] = ML_BOTH_ARMS_CLASS_CODES[rank + 6]
        runs.append(OpportunityValidationRun(f"S3-{name}.dat", values, mask, labels))
    weights = rng.standard_normal((FEATURE_DIM + 1, 18)) * 0.01
    model = WeightedRidgeModel(weights, FEATURE_DIM, ML_BOTH_ARMS_CLASS_CODES)
    static = {target: reporter_pairs(target)[0] for target in range(5)}
    class_weights = {code: 1.0 for code in ML_BOTH_ARMS_CLASS_CODES}
    return runs, model, static, class_weights


def test_core_is_deterministic_unbound_and_budget_explicit() -> None:
    runs, model, static, class_weights = _fixture()
    first = run_opportunity_information_gate(runs, model, static, class_weights)
    repeated = run_opportunity_information_gate(runs, model, static, class_weights)

    assert first == repeated
    assert first["schema"].endswith(".unbound.v1")
    assert first["evidence_scope"] == "in_memory_unbound"
    assert "decision" not in first
    assert set(first["metrics"]) == {
        "local", "train_static", "round_robin", "target_aware_oracle"
    }
    assert len(first["group_metrics"]["local"]) == 30
    assert first["selection"]["expected_groups"] == 30
    assert first["selection"]["adjacent_pair_comparisons"] == 30
    assert len(first["null_control"]["gains"]) == 256
    assert first["budget"]["routed_reporters_k"] == 2
    assert first["budget"]["selection_compute_equal"] is False
    assert first["scientific_flags"]["held_out_test_consulted"] is False


def test_core_rejects_nonfrozen_config_or_source_identity() -> None:
    runs, model, static, class_weights = _fixture()
    with pytest.raises(ValueError, match="frozen v1"):
        run_opportunity_information_gate(
            runs,
            model,
            static,
            class_weights,
            replace(OpportunityInformationConfig(), min_oracle_relative_gain=0.0),
        )

    relabelled = list(runs)
    first = relabelled[0]
    relabelled[0] = OpportunityValidationRun(
        "fabricated.dat", first.values, first.mask, first.labels
    )
    with pytest.raises(ValueError, match="run identity"):
        run_opportunity_information_gate(relabelled, model, static, class_weights)


def test_core_rejects_validation_label_outside_train_support() -> None:
    runs, model, static, class_weights = _fixture()
    changed = list(runs)
    first = changed[0]
    labels = first.labels.copy()
    labels[32] = 999_999
    changed[0] = OpportunityValidationRun(
        first.file_name, first.values, first.mask, labels
    )
    with pytest.raises(ValueError, match="train support"):
        run_opportunity_information_gate(changed, model, static, class_weights)
