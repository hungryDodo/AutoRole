from __future__ import annotations

from dataclasses import replace
import hashlib

import numpy as np

from autorole.train.opportunity_information_model import (
    build_all_target_window_arm_features,
    reporter_pairs,
)
from autorole.train.opportunity_information_prepare import (
    RUN_NAMES,
    OpportunityTrainRun,
    materialize_run_rows,
    prepare_opportunity_information,
)


CLASSES = (0, 1)


def _source_sha(subject: int, run_name: str, suffix: str = "") -> str:
    return hashlib.sha256(f"S{subject}-{run_name}:{suffix}".encode()).hexdigest()


def _records() -> tuple[OpportunityTrainRun, ...]:
    records = []
    for subject in (1, 2):
        for run_index, run_name in enumerate(RUN_NAMES):
            rng = np.random.default_rng(subject * 100 + run_index)
            values = rng.standard_normal((160, 5, 13)) * 0.05
            mask = np.ones_like(values)
            labels = np.zeros(160, dtype=np.int64)
            labels[96:160] = 1
            values[32:96, :, 0] -= 1.0
            values[96:160, :, 0] += 1.0
            records.append(
                OpportunityTrainRun(
                    subject=subject,
                    run_name=run_name,
                    values=values,
                    mask=mask,
                    labels=labels,
                    source_sha256=_source_sha(subject, run_name),
                )
            )
    return tuple(records)


def _fold(prepared, run_name: str):
    return next(fold for fold in prepared.oof_folds if fold.run_name == run_name)


def test_prepare_is_deterministic_run_safe_and_exact_k2() -> None:
    records = _records()
    first = prepare_opportunity_information(records, class_codes=CLASSES)
    repeated = prepare_opportunity_information(records, class_codes=CLASSES)

    assert first.class_codes == CLASSES
    assert first.class_weight_scope == "all_s1_s2_final_model_and_oof_scoring"
    assert first.class_weights == {0: 1.0, 1: 1.0}
    assert first.train_summary["run_count"] == 12
    assert first.train_summary["window_count"] == 24
    assert first.train_summary["expanded_training_rows"] == 24 * 5 * 7
    assert first.train_summary["oof_group_count"] == 12 * 5
    assert set(first.train_summary["windows_by_group"].values()) == {2}
    assert first.train_summary == repeated.train_summary
    np.testing.assert_array_equal(first.model_weights, repeated.model_weights)
    assert first.static_pairs_by_target == repeated.static_pairs_by_target

    assert len(first.oof_folds) == 6
    for fold in first.oof_folds:
        assert fold.held_groups == (
            f"S1-{fold.run_name}",
            f"S2-{fold.run_name}",
        )
        assert len(fold.fit_groups) == 10
        assert all(not group.endswith(f"-{fold.run_name}") for group in fold.fit_groups)
    for target, pair in first.static_pairs_by_target.items():
        assert pair in reporter_pairs(target)
        assert len(first.oof_pair_group_losses[target][pair]) == 12


def test_mutating_held_fold_cannot_change_that_folds_fit_model() -> None:
    records = _records()
    baseline = prepare_opportunity_information(records, class_codes=CLASSES)
    changed = []
    for record in records:
        if record.run_name == "ADL1":
            values = record.values.copy()
            values += 50.0
            changed.append(
                replace(
                    record,
                    values=values,
                    source_sha256=_source_sha(record.subject, record.run_name, "changed"),
                )
            )
        else:
            changed.append(record)
    mutated = prepare_opportunity_information(tuple(changed), class_codes=CLASSES)

    base_fold = _fold(baseline, "ADL1")
    changed_fold = _fold(mutated, "ADL1")
    assert base_fold.fit_model_sha256 == changed_fold.fit_model_sha256
    np.testing.assert_array_equal(
        base_fold.fit_model.weights, changed_fold.fit_model.weights
    )
    assert baseline.train_summary["trace_sha256"] != mutated.train_summary["trace_sha256"]


def test_mutating_held_fold_labels_cannot_change_fit_weights_or_model() -> None:
    records = _records()
    baseline = prepare_opportunity_information(records, class_codes=CLASSES)
    changed = []
    for record in records:
        if record.run_name == "ADL1":
            labels = np.zeros_like(record.labels)
            changed.append(
                replace(
                    record,
                    labels=labels,
                    source_sha256=_source_sha(record.subject, record.run_name, "labels"),
                )
            )
        else:
            changed.append(record)
    mutated = prepare_opportunity_information(tuple(changed), class_codes=CLASSES)

    base_fold = _fold(baseline, "ADL1")
    changed_fold = _fold(mutated, "ADL1")
    assert base_fold.fit_class_weights == changed_fold.fit_class_weights
    assert base_fold.fit_model_sha256 == changed_fold.fit_model_sha256
    np.testing.assert_array_equal(base_fold.fit_model.weights, changed_fold.fit_model.weights)
    assert baseline.class_weights != mutated.class_weights


def test_materialized_target_rows_exclude_target_current_observation() -> None:
    record = _records()[0]
    baseline = materialize_run_rows(record)
    values = record.values.copy()
    mask = record.mask.copy()
    # Mutate only the final window's current target span.  Earlier spans can be
    # legitimate prehistory for later windows and therefore must not be treated
    # as counterfactual "current" observations for every window at once.
    start = int(baseline.window_starts[-1])
    values[start : start + 64, 2] = 1e20
    mask[start : start + 64, 2] = 1.0 - mask[start : start + 64, 2]
    changed = materialize_run_rows(replace(record, values=values, mask=mask))

    target_rows = baseline.targets == 2
    np.testing.assert_array_equal(
        baseline.design[target_rows], changed.design[target_rows]
    )
    assert np.any(baseline.design[~target_rows] != changed.design[~target_rows])


def test_vectorized_materialization_matches_public_feature_reference_exactly() -> None:
    record = _records()[0]
    rows = materialize_run_rows(record)
    expected = []
    for start in rows.window_starts:
        for _, arms in build_all_target_window_arm_features(
            record.values, record.mask, start=start
        ):
            expected.extend(feature for _, feature in arms)
    np.testing.assert_array_equal(rows.design, np.stack(expected))


def test_prepare_rejects_incomplete_or_duplicate_run_matrix() -> None:
    records = _records()
    for invalid in (records[:-1], (*records, records[0])):
        try:
            prepare_opportunity_information(invalid, class_codes=CLASSES)
        except ValueError as error:
            assert "exactly S1/S2 x six run names" in str(error)
        else:
            raise AssertionError("invalid train run matrix was accepted")
