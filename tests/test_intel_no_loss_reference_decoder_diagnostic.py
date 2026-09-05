"""Synthetic-only checks for the isolated Intel no-loss factorial diagnostic."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from autorole.data.intel_no_loss_reference_decoder_diagnostic import (
    HorizonInput,
    decode_frozen_tape,
    fit_event_r20_threshold,
    fit_no_loss_model,
    freeze_action_tape,
    run_no_loss_reference_decoder_factorial,
)


def _series(seed: int, rows: int = 420, nodes: int = 8) -> tuple[np.ndarray, np.ndarray]:
    generator = np.random.default_rng(seed)
    values = np.zeros((rows, nodes), dtype=np.float64)
    common = 0.0
    local = np.zeros(nodes)
    phases = np.linspace(0.0, 1.6, nodes)
    for row in range(rows):
        common = 0.94 * common + generator.normal(0.0, 0.32)
        local = 0.72 * local + generator.normal(0.0, 0.18, nodes)
        values[row] = 21.0 + common + local + 0.45 * np.sin(row / 17.0 + phases)
        if row in (307, 308, 356):
            values[row, row % nodes] += 2.5
    observed = np.ones_like(values, dtype=bool)
    observed[::31, 1] = False
    observed[7::43, 6] = False
    return values, observed


def _spec(seed: int) -> HorizonInput:
    values, observed = _series(seed)
    return HorizonInput(values, observed, range(0, 160), range(160, 270), range(270, 420))


def test_factorial_has_two_horizons_eight_arms_and_explicit_effects() -> None:
    result = run_no_loss_reference_decoder_factorial(
        {"five_minute": _spec(11), "fifteen_minute": _spec(12)}
    )
    assert result["boundaries"] == {
        "caller_supplied_arrays_only": True,
        "filesystem_or_dataset_loader_access": False,
        "held_or_fresh_data_opened": False,
        "no_loss": True,
        "actions_frozen_before_decoder_and_silence_replay": True,
        "event_threshold_fit_on_validation_only": True,
        "consumed_silence_is_free_information_diagnostic": True,
        "consumed_silence_system_benefit_eligible": False,
        "listener_status_work_accounted": False,
    }
    for horizon in result["horizons"].values():
        assert len(horizon["arms"]) == 8
        effects = horizon["effects"]
        assert set(effects["selector_main_effects"]) == {"event_r20", "age_k4"}
        assert set(effects["decoder_main_effect"]["by_selector"]) == {
            "periodic_k4", "event_r20", "age_k4"
        }
        assert effects["silence_main_effect"]["diagnostic_only"] is True
        assert effects["interactions"]["selector_by_silence"]["estimable"] is False


def test_each_selector_uses_one_frozen_tape_across_replays() -> None:
    result = run_no_loss_reference_decoder_factorial(
        {"five_minute": _spec(21), "fifteen_minute": _spec(22)}
    )
    for horizon in result["horizons"].values():
        grouped: dict[str, set[str]] = {}
        for row in horizon["arms"].values():
            grouped.setdefault(row["selector"], set()).add(row["action_sha256"])
        assert all(len(digests) == 1 for digests in grouped.values())
        assert 0.0 < horizon["tapes"]["event_r20"]["steady_report_rate"] < 0.5
        full_counts = {row["full_n"] for row in horizon["arms"].values()}
        assert len(full_counts) == 1


def test_target_perturbation_changes_scores_not_frozen_actions() -> None:
    spec = _spec(31)
    model = fit_no_loss_model(spec.values, spec.observed, spec.model_fit_indices)
    threshold = fit_event_r20_threshold(
        spec.values, spec.observed, spec.event_validation_indices, model
    )
    tape = freeze_action_tape(
        spec.values, spec.observed, spec.evaluation_indices, model,
        "event_r20", event_threshold=threshold,
    )
    original = decode_frozen_tape(spec.values, spec.observed, model, tape, "full", "ignored")
    changed = copy.deepcopy(spec.values)
    targets = np.asarray([step.target_index for step in tape.steps])
    changed[targets, 0] += 4.0
    replay = decode_frozen_tape(changed, spec.observed, model, tape, "full", "ignored")
    assert replay.summary["action_sha256"] == original.summary["action_sha256"]
    assert replay.summary["full_mse"] != original.summary["full_mse"]


def test_consumed_silence_changes_only_event_decoder_and_is_not_system_evidence() -> None:
    spec = _spec(41)
    model = fit_no_loss_model(spec.values, spec.observed, spec.model_fit_indices)
    threshold = fit_event_r20_threshold(
        spec.values, spec.observed, spec.event_validation_indices, model
    )
    event = freeze_action_tape(
        spec.values, spec.observed, spec.evaluation_indices, model,
        "event_r20", event_threshold=threshold,
    )
    ignored = decode_frozen_tape(spec.values, spec.observed, model, event, "full", "ignored")
    consumed = decode_frozen_tape(spec.values, spec.observed, model, event, "full", "consumed")
    assert consumed.summary["silence_nodes_consumed"] > 0
    assert consumed.summary["full_mse"] != ignored.summary["full_mse"]
    assert consumed.summary["reports"] == ignored.summary["reports"]
    assert consumed.summary["system_benefit_eligible"] is False
    assert consumed.summary["listener_work_accounted"] is False
    periodic = freeze_action_tape(
        spec.values, spec.observed, spec.evaluation_indices, model, "periodic_k4"
    )
    with pytest.raises(ValueError, match="silence mode"):
        decode_frozen_tape(spec.values, spec.observed, model, periodic, "full", "consumed")


def test_common_masks_are_reported_for_every_planned_pair() -> None:
    result = run_no_loss_reference_decoder_factorial(
        {"five_minute": _spec(51), "fifteen_minute": _spec(52)}
    )
    for horizon in result["horizons"].values():
        comparisons = horizon["common_mask_comparisons"]
        assert len(comparisons) == 10
        assert all(row["common_unreported_n"] > 0 for row in comparisons)
        assert len({row["full_n"] for row in comparisons}) == 1
        assert all(np.isfinite(row["left_relative_gain"]) for row in comparisons)


def test_fail_closed_on_overlapping_splits_or_non_event_silence() -> None:
    spec = _spec(61)
    bad = HorizonInput(
        spec.values, spec.observed, range(0, 160), range(150, 270), range(270, 420)
    )
    with pytest.raises(ValueError, match="disjoint"):
        run_no_loss_reference_decoder_factorial(
            {"five_minute": bad, "fifteen_minute": _spec(62)}
        )
