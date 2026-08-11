"""Aggregation-only helpers for the OPPORTUNITY pair-interaction gate."""

from __future__ import annotations

import numpy as np

import autorole.train.opportunity_selector_gate as base
from autorole.train.opportunity_information_model import ML_BOTH_ARMS_CLASS_CODES
from autorole.train.opportunity_pair_interaction_model import EMBEDDING_DIM
from autorole.train.opportunity_information_prepare import RUN_NAMES
from autorole.train.opportunity_pair_interaction_decision import (
    REFERENCE_ARM,
    SHIFT_CELL_ORDER,
    shift_cell_order_records,
)
from autorole.train.opportunity_selector_model import BID_FEATURE_DIM, schedule_sha256


ARMS = base.ARMS


def aggregate_pair_interaction(
    cells, schedules, context, shift_seed: int, shift_replicates: int
):
    arm_metrics = {
        arm: float(np.mean([cell["losses"][arm] for cell in cells])) for arm in ARMS
    }
    reference_arm = REFERENCE_ARM
    reference = arm_metrics[reference_arm]
    gain = lambda arm: base._relative_gain(reference, arm_metrics[arm])
    run_metrics = {
        group: {
            arm: float(
                np.mean(
                    [cell["losses"][arm] for cell in cells if cell["group"] == group]
                )
            )
            for arm in ARMS
        }
        for group in sorted(context)
    }
    fold_metrics = {
        fold: {
            arm: float(
                np.mean(
                    [cell["losses"][arm] for cell in cells if cell["fold"] == fold]
                )
            )
            for arm in ARMS
        }
        for fold in RUN_NAMES
    }
    changes = sum(
        int(np.count_nonzero(values[1:] != values[:-1]))
        for values in schedules["learned"].values()
    )
    opportunities = sum(
        (len(values) - 1) * 5 for values in schedules["learned"].values()
    )
    shift_gains, shift_losses, shifts, shift_hashes = [], [], [], []
    for replicate in range(shift_replicates):
        shifted, offsets = base.run_local_schedule_shift(
            schedules["learned"], seed=shift_seed + replicate
        )
        losses_by_group = {}
        for group in sorted(shifted):
            indices = shifted[group]
            cube, labels, class_weights = context[group]
            losses_by_group[group] = base._cell_losses(
                cube,
                labels,
                {"shifted": indices},
                ML_BOTH_ARMS_CLASS_CODES,
                class_weights,
            )
        shifted_cells = [
            float(losses_by_group[group][target]["shifted"])
            for group, _fold, target in SHIFT_CELL_ORDER
        ]
        shift_gains.append(
            base._relative_gain(reference, float(np.mean(shifted_cells)))
        )
        shift_losses.append(shifted_cells)
        shifts.append(offsets)
        shift_hashes.append(schedule_sha256(shifted))
    learned_gain, oracle_gain = gain("learned"), gain("target_aware_oracle")
    shift_p95 = float(np.percentile(shift_gains, 95, method="linear"))
    metrics = {
        "learned_relative_gain": learned_gain,
        "oracle_relative_gain": oracle_gain,
        "identity_only_relative_gain": gain("identity_only"),
        "clock_only_relative_gain": gain("clock_only"),
        "oracle_headroom_recovery_fraction": (
            learned_gain / oracle_gain if oracle_gain > 0 else 0.0
        ),
        "adjacent_pair_change_fraction": changes / opportunities,
        "gain_over_identity_only": learned_gain - gain("identity_only"),
        "gain_over_clock_only": learned_gain - gain("clock_only"),
        "schedule_shift_gain_p95": shift_p95,
        "gain_over_schedule_shift_p95": learned_gain - shift_p95,
        "schedule_shift_retained_positive_gain": float(
            max(0.0, shift_p95)
            / max(abs(learned_gain), np.finfo(float).eps)
        ),
    }
    counts = {
        "outer_folds": 6,
        "subject_runs": 12,
        "correlated_subject_run_target_groups": 60,
        "fold_wins": sum(
            fold_metrics[fold]["learned"] < fold_metrics[fold][reference_arm]
            for fold in RUN_NAMES
        ),
        "run_wins": sum(
            row["learned"] < row[reference_arm] for row in run_metrics.values()
        ),
        "cell_wins": sum(
            cell["losses"]["learned"] < cell["losses"][reference_arm]
            for cell in cells
        ),
        "adjacent_changes": changes,
        "adjacent_change_opportunities": opportunities,
        "schedule_shift_replicates": shift_replicates,
        "embedding_scalars_per_reporter": 2,
        "reporter_embedding_shared_weight_parameters": (
            BID_FEATURE_DIM * EMBEDDING_DIM
        ),
        "reporter_embedding_multiply_accumulate_terms_per_candidate_per_target": (
            BID_FEATURE_DIM * EMBEDDING_DIM
        ),
        "reporter_embedding_multiply_accumulate_terms_per_target_window": (
            4 * BID_FEATURE_DIM * EMBEDDING_DIM
        ),
        "interaction_constants_per_fold": 15,
        "pair_bias_constants_per_fold": 30,
        "pair_edge_evaluations_per_target": 6,
    }
    shift = {
        "seed": shift_seed,
        "cell_order": shift_cell_order_records(),
        "per_cell_losses": shift_losses,
        "gains": shift_gains,
        "run_shifts": shifts,
        "schedule_sha256": shift_hashes,
        "input_state_was_shifted": False,
    }
    return arm_metrics, metrics, counts, reference_arm, run_metrics, fold_metrics, shift


__all__ = ["aggregate_pair_interaction"]
