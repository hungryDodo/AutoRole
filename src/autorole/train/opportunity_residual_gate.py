"""S1/S2 nested-OOF static-anchored residual selector gate v2.

The module consumes verified in-memory train runs, owns no I/O, and returns
only unbound evidence.  Fold-local pair constants never use outer-held data.
"""

from __future__ import annotations

import hashlib
from typing import Mapping, Sequence

import numpy as np

import autorole.train.opportunity_selector_gate as base
from autorole.train.opportunity_information_model import (
    ML_BOTH_ARMS_CLASS_CODES,
    reporter_pairs,
    weighted_one_hot_mse,
    window_starts_for_run,
)
from autorole.train.opportunity_information_prepare import OpportunityTrainRun, RUN_NAMES
from autorole.train.opportunity_residual_model import (
    EDGE_EVALUATIONS_PER_TARGET,
    PAIR_BIAS_CONSTANT_COUNT,
    PairBias,
    residual_training_targets,
)
from autorole.train.opportunity_selector_model import BID_FEATURE_DIM, ScalarBidderModel, schedule_sha256, teacher_local_minus_pair_utilities, teacher_six_pair_row_losses


FAILURE_SCOPE = "reject_static_anchored_additive_residual_v2_family"
PASS_SCOPE = "allow_only_source_bound_lifecycle_freeze_for_residual_v2_host_mechanism_review"
ARMS = (*base.ARMS, "additive_v1_ablation")
evaluate_gate_checks = base.evaluate_gate_checks


def pair_bias_from_group_losses(
    losses: Mapping, outer_groups: Sequence[str]
) -> tuple[PairBias, dict[int, tuple[int, int]]]:
    """Return bias=-10-group nested-OOF macro loss and its static argmax."""

    groups = tuple(outer_groups)
    if len(groups) != 10 or len(set(groups)) != 10 or any(not isinstance(x, str) for x in groups):
        raise ValueError("pair losses must exactly cover ten outer-fit groups")
    expected_groups = set(groups)
    if not isinstance(losses, Mapping) or set(losses) != set(range(5)):
        raise ValueError("pair losses must cover all five targets")
    values = np.empty((5, 6), dtype=np.float64)
    for target in range(5):
        pairs = reporter_pairs(target)
        if not isinstance(losses[target], Mapping) or set(losses[target]) != set(pairs):
            raise ValueError("pair losses must cover all six canonical target pairs")
        for index, pair in enumerate(pairs):
            row = losses[target][pair]
            if not isinstance(row, Mapping) or set(row) != expected_groups:
                raise ValueError("pair losses must exactly cover ten outer-fit groups")
            samples = np.asarray([row[group] for group in groups], dtype=np.float64)
            if not np.all(np.isfinite(samples)):
                raise ValueError("pair group losses must be finite")
            values[target, index] = -float(samples.mean())
    bias = PairBias(values)
    static = {
        target: reporter_pairs(target)[int(np.argmax(values[target]))]
        for target in range(5)
    }
    return bias, static


def residual_pair_indices(
    design: np.ndarray, bidder: ScalarBidderModel, pair_bias: PairBias
) -> np.ndarray:
    """Enumerate all six edges as frozen bias plus two residual bids."""

    rows = np.asarray(design, dtype=np.float64)
    if (
        rows.ndim != 4 or rows.shape[1:] != (5, 6, BID_FEATURE_DIM)
        or not np.all(np.isfinite(rows)) or not isinstance(bidder, ScalarBidderModel)
        or not isinstance(pair_bias, PairBias)
    ):
        raise ValueError("residual pair design/model/bias is invalid")
    residual = bidder.predict(rows.reshape(-1, BID_FEATURE_DIM)).reshape(rows.shape[:3])
    return np.argmax(residual + pair_bias.values[None, :, :], axis=2).astype(np.int8)


def actor_residual_pair_indices(
    record: OpportunityTrainRun,
    bidder: ScalarBidderModel,
    pair_bias: PairBias,
    *,
    feature_kind: str,
) -> np.ndarray:
    return residual_pair_indices(base._actor_designs(record, feature_kind), bidder, pair_bias)


def _bias_sha(pair_bias: PairBias) -> str:
    values = np.ascontiguousarray(pair_bias.values, dtype="<f8")
    digest = hashlib.sha256(str(values.shape).encode())
    digest.update(values.tobytes())
    return digest.hexdigest()


def _json_group_losses(losses) -> dict[str, object]:
    return {
        str(target): {
            f"{left}-{right}": dict(sorted(groups.items()))
            for (left, right), groups in pairs.items()
        }
        for target, pairs in losses.items()
    }


def _bidder_weights(fit, rows, classes):
    """Fit teacher weights on the same eight groups as its inner decoder."""

    return base._weights(fit, rows, classes)


def _train_outer_residual(outer, held, rows, classes, ridge):
    outer_groups = tuple(record.group_id for record in outer)
    if len(outer_groups) != 10 or any(record.run_name == held for record in outer):
        raise ValueError("residual outer fold must contain the ten non-held groups")
    outer_weights = base._weights(outer, rows, classes)
    losses = {target: {pair: {} for pair in reporter_pairs(target)} for target in range(5)}
    cubes, inner_hashes, inner_weights = {}, {}, {}
    for teacher in RUN_NAMES:
        if teacher == held:
            continue
        fit = tuple(record for record in outer if record.run_name != teacher)
        if len(fit) != 8:
            raise ValueError("residual inner fold must exclude held and teacher run names")
        inner_weights[teacher] = _bidder_weights(fit, rows, classes)
        decoder = base._fit_decoder(fit, rows, classes, ridge)
        inner_hashes[teacher] = base._model_sha(decoder)
        for record in (row for row in outer if row.run_name == teacher):
            run = rows[record.group_id]
            cube = base._prediction_cube(decoder, run, classes)
            cubes[record.group_id] = cube
            for target in range(5):
                for index, pair in enumerate(reporter_pairs(target)):
                    losses[target][pair][record.group_id] = weighted_one_hot_mse(
                        cube[:, target, index + 1], run.window_labels,
                        classes, outer_weights,
                    )
    pair_bias, static = pair_bias_from_group_losses(losses, outer_groups)
    kinds = ("local", "identity", "clock")
    grams = {kind: np.zeros((BID_FEATURE_DIM, BID_FEATURE_DIM)) for kind in kinds}
    crosses = {kind: np.zeros(BID_FEATURE_DIM) for kind in kinds}
    v1_gram = np.zeros((BID_FEATURE_DIM, BID_FEATURE_DIM))
    v1_cross = np.zeros(BID_FEATURE_DIM)
    for teacher in RUN_NAMES:
        if teacher == held:
            continue
        for record in (row for row in outer if row.run_name == teacher):
            run, cube = rows[record.group_id], cubes[record.group_id]
            designs = {kind: base._actor_designs(record, kind) for kind in kinds}
            for target in range(5):
                utility = teacher_local_minus_pair_utilities(
                    cube[:, target, 0], cube[:, target, 1:], run.window_labels, classes
                )
                residual = residual_training_targets(utility, pair_bias, target=target)
                sample = np.repeat([
                    inner_weights[teacher][int(label)] for label in run.window_labels
                ], 6)
                for kind in kinds:
                    design = designs[kind][:, target].reshape(-1, BID_FEATURE_DIM)
                    grams[kind] += design.T @ (sample[:, None] * design)
                    crosses[kind] += design.T @ (sample * residual.reshape(-1))
                local = designs["local"][:, target].reshape(-1, BID_FEATURE_DIM)
                v1_gram += local.T @ (sample[:, None] * local)
                v1_cross += local.T @ (sample * utility.reshape(-1))
    bidders = {
        kind: base._fit_scalar_from_statistics(gram, crosses[kind], ridge)
        for kind, gram in grams.items()
    }
    ablation = base._fit_scalar_from_statistics(v1_gram, v1_cross, ridge)
    provenance = {
        "formula": "negative_outer_fit_nested_oof_group_macro_pair_loss",
        "outer_fit_groups": list(outer_groups),
        "inner_fit_groups": {
            teacher: [record.group_id for record in outer if record.run_name != teacher]
            for teacher in RUN_NAMES if teacher != held
        },
        "bidder_class_weights_by_teacher": {
            teacher: {str(code): value for code, value in weights.items()}
            for teacher, weights in inner_weights.items()
        },
        "group_pair_losses": _json_group_losses(losses),
    }
    return bidders, ablation, pair_bias, static, outer_weights, inner_hashes, provenance


def _aggregate(cells, schedules, decoder_context, shift_seed, shift_replicates):
    metrics_by_arm = {
        arm: float(np.mean([cell["losses"][arm] for cell in cells])) for arm in ARMS
    }
    reference_arm = min(
        ("local", "train_static", "round_robin"),
        key=lambda arm: (metrics_by_arm[arm], arm),
    )
    reference = metrics_by_arm[reference_arm]
    gain = lambda arm: base._relative_gain(reference, metrics_by_arm[arm])
    run_metrics = {
        group: {arm: float(np.mean([c["losses"][arm] for c in cells if c["group"] == group])) for arm in ARMS}
        for group in sorted(decoder_context)
    }
    fold_metrics = {
        fold: {arm: float(np.mean([c["losses"][arm] for c in cells if c["fold"] == fold])) for arm in ARMS}
        for fold in RUN_NAMES
    }
    changes = sum(int(np.count_nonzero(x[1:] != x[:-1])) for x in schedules["learned"].values())
    opportunities = sum((len(x) - 1) * 5 for x in schedules["learned"].values())
    shift_gains, shifts, shift_hashes = [], [], []
    for replicate in range(shift_replicates):
        shifted, offsets = base.run_local_schedule_shift(
            schedules["learned"], seed=shift_seed + replicate
        )
        shifted_cells = []
        for group, indices in shifted.items():
            cube, labels, weights = decoder_context[group]
            loss = base._cell_losses(cube, labels, {"shifted": indices}, ML_BOTH_ARMS_CLASS_CODES, weights)
            shifted_cells.extend(loss[target]["shifted"] for target in range(5))
        shift_gains.append(base._relative_gain(reference, float(np.mean(shifted_cells))))
        shifts.append(offsets)
        shift_hashes.append(schedule_sha256(shifted))
    learned_gain, oracle_gain = gain("learned"), gain("target_aware_oracle")
    shift_p95 = float(np.percentile(shift_gains, 95, method="linear"))
    metrics = {
        "learned_relative_gain": learned_gain,
        "oracle_relative_gain": oracle_gain,
        "identity_only_relative_gain": gain("identity_only"),
        "clock_only_relative_gain": gain("clock_only"),
        "additive_v1_ablation_relative_gain": gain("additive_v1_ablation"),
        "oracle_headroom_recovery_fraction": learned_gain / oracle_gain if oracle_gain > 0 else 0.0,
        "adjacent_pair_change_fraction": changes / opportunities,
        "gain_over_identity_only": learned_gain - gain("identity_only"),
        "gain_over_clock_only": learned_gain - gain("clock_only"),
        "gain_over_additive_v1_ablation": learned_gain - gain("additive_v1_ablation"),
        "schedule_shift_gain_p95": shift_p95,
        "gain_over_schedule_shift_p95": learned_gain - shift_p95,
        "schedule_shift_retained_positive_gain": max(0.0, shift_p95) / max(abs(learned_gain), np.finfo(float).eps),
    }
    counts = {
        "outer_folds": 6, "subject_runs": 12,
        "correlated_subject_run_target_groups": 60,
        "fold_wins": sum(fold_metrics[f]["learned"] < fold_metrics[f][reference_arm] for f in RUN_NAMES),
        "run_wins": sum(row["learned"] < row[reference_arm] for row in run_metrics.values()),
        "cell_wins": sum(c["losses"]["learned"] < c["losses"][reference_arm] for c in cells),
        "adjacent_changes": changes, "adjacent_change_opportunities": opportunities,
        "schedule_shift_replicates": shift_replicates,
        "pair_bias_constants_per_fold": PAIR_BIAS_CONSTANT_COUNT,
        "pair_edge_evaluations_per_target": EDGE_EVALUATIONS_PER_TARGET,
    }
    return metrics_by_arm, metrics, counts, reference_arm, run_metrics, fold_metrics, {
        "seed": shift_seed, "gains": shift_gains, "run_shifts": shifts,
        "schedule_sha256": shift_hashes, "input_state_was_shifted": False,
    }


def run_opportunity_residual_gate(
    data: Sequence[OpportunityTrainRun], *, ridge: float = 1e-3,
    schedule_shift_seed: int = 73, schedule_shift_replicates: int = 256,
) -> dict[str, object]:
    records = base._canonical_records(data)
    valid_seed = isinstance(schedule_shift_seed, (int, np.integer)) and not isinstance(schedule_shift_seed, (bool, np.bool_))
    valid_replicates = isinstance(schedule_shift_replicates, (int, np.integer)) and not isinstance(schedule_shift_replicates, (bool, np.bool_))
    if ridge != 1e-3 or not valid_seed or not valid_replicates or schedule_shift_seed != 73 or schedule_shift_replicates != 256:
        raise ValueError("residual gate ridge/schedule-shift contract is frozen")
    if any(len(window_starts_for_run(len(record.values))) < 2 for record in records):
        raise ValueError("residual gate requires two windows per run")
    classes, rows = ML_BOTH_ARMS_CLASS_CODES, base._DecoderRows(records, ML_BOTH_ARMS_CLASS_CODES)
    schedules = {arm: {} for arm in ARMS if arm != "local"}
    cells, context, biases, provenance = [], {}, {}, {}
    hashes = {"outer": {}, "inner": {}, "residual_bidder": {}, "additive_v1_ablation": {}, "pair_bias": {}}
    zero_model = ScalarBidderModel(np.zeros(BID_FEATURE_DIM))
    for held in RUN_NAMES:
        outer = tuple(record for record in records if record.run_name != held)
        trained = _train_outer_residual(outer, held, rows, classes, ridge)
        bidders, ablation, bias, static, weights, inner, bias_source = trained
        decoder = base._fit_decoder(outer, rows, classes, ridge)
        biases[held], provenance[held] = bias.values.tolist(), bias_source
        hashes["outer"][held], hashes["inner"][held] = base._model_sha(decoder), inner
        hashes["residual_bidder"][held] = {kind: base._model_sha(model) for kind, model in bidders.items()}
        hashes["additive_v1_ablation"][held], hashes["pair_bias"][held] = base._model_sha(ablation), _bias_sha(bias)
        for record in (row for row in records if row.run_name == held):
            run, group = rows[record.group_id], record.group_id
            cube = base._prediction_cube(decoder, run, classes)
            actor_designs = {kind: base._actor_designs(record, kind) for kind in ("local", "identity", "clock")}
            anchored = {
                name: residual_pair_indices(actor_designs[kind], bidders[kind], bias)
                for name, kind in (("learned", "local"), ("identity_only", "identity"), ("clock_only", "clock"))
            }
            static_row = np.argmax(bias.values, axis=1).astype(np.int8)
            static_indices = np.repeat(static_row[None, :], len(run.window_starts), axis=0)
            if not np.array_equal(residual_pair_indices(actor_designs["local"], zero_model, bias), static_indices):
                raise AssertionError("zero residual no longer reproduces train-static")
            v1_scores = ablation.predict(actor_designs["local"].reshape(-1, BID_FEATURE_DIM)).reshape(actor_designs["local"].shape[:3])
            pair_losses = np.stack([
                teacher_six_pair_row_losses(cube[:, target, 1:], run.window_labels, classes)
                for target in range(5)
            ], axis=1)
            run_schedules = {
                "train_static": static_indices,
                "round_robin": base.round_robin_pair_indices(record),
                **anchored,
                "target_aware_oracle": np.argmin(pair_losses, axis=2).astype(np.int8),
                "additive_v1_ablation": np.argmax(v1_scores, axis=2).astype(np.int8),
            }
            for arm, values in run_schedules.items():
                schedules[arm][group] = values
            loss = base._cell_losses(cube, run.window_labels, run_schedules, classes, weights)
            cells.extend({"group": group, "fold": held, "target": target, "losses": row} for target, row in loss.items())
            context[group] = (cube, run.window_labels, weights)
    aggregated = _aggregate(cells, schedules, context, schedule_shift_seed, schedule_shift_replicates)
    metrics_by_arm, metrics, counts, reference, run_metrics, fold_metrics, shift = aggregated
    checks = evaluate_gate_checks(metrics, counts)
    return {
        "schema": "autorole.opportunity-residual-selector-result.unbound.v2",
        "evidence_scope": "in_memory_s1_s2_nested_oof_unbound_v2",
        "unbound_outcome": "PASS" if checks["all"] else "FAIL",
        "unbound_scope_action": PASS_SCOPE if checks["all"] else FAILURE_SCOPE,
        "metrics_by_arm": metrics_by_arm, "metrics": metrics, "reference_arm": reference,
        "counts": counts, "checks": checks, "cell_metrics": cells,
        "run_metrics": run_metrics, "fold_metrics": fold_metrics,
        "nested_membership": base.nested_fold_membership(records),
        "pair_bias_by_fold": biases, "bias_provenance_by_fold": provenance,
        "pair_bias_sha256_by_arm_by_fold": {
            arm: dict(hashes["pair_bias"])
            for arm in ("learned", "identity_only", "clock_only")
        },
        "schedule_pair_indices_by_arm": {arm: {group: x.tolist() for group, x in values.items()} for arm, values in schedules.items()},
        "schedule_sha256_by_arm": {arm: schedule_sha256(values) for arm, values in schedules.items()},
        "pair_index_contract_by_target": {
            str(target): [list(pair) for pair in reporter_pairs(target)]
            for target in range(5)
        },
        "learned_pair_occupancy_by_target": base._occupancy(schedules["learned"]),
        "schedule_temporal_shift": shift,
        "hashes": {"input_trace_sha256": base._input_sha(records), "models": hashes},
        "budget": {
            "accounting_unit": "per_target_counterfactual_window",
            "simultaneous_five_target_network_multiplier": 5,
            "candidates_per_target": 4, "selected_payload_reporters_k": 2,
            "task_dependent_bid_scalars_per_window": 4,
            "selected_pair_control_fields_per_window": 1,
            "target_pair_bias_constants": PAIR_BIAS_CONSTANT_COUNT,
            "target_pair_edges_evaluated_per_window": EDGE_EVALUATIONS_PER_TARGET,
            "selected_payload_scalars_per_window": 1664,
            "selected_payload_mask_bits_per_window": 1664,
            "decoder_forwards_per_window": 1, "retries_or_fallback": 0,
            "all_candidates_sense_and_summarize_current_window": True,
            "static_and_round_robin_reserve_same_logical_bid_slots": True,
            "communication_equal_to_v1": True,
            "target_selection_compute_equal_to_v1": False,
            "actual_selection_compute_equal": False,
            "compute_airtime_or_energy_equality_claim": False,
            "sensing_or_early_compute_gating_claim": False,
        },
        "scientific_flags": {
            "static_anchored_pair_bias": True,
            "controls_share_fold_pair_bias": True,
            "additive_v1_ablation_uses_pair_bias": False,
            "zero_residual_exactly_matches_train_static": True,
            "post_v1_exploratory": True,
            "confirmatory_validation": False,
            "local_observation_schedule": True,
            "failure_scope": FAILURE_SCOPE,
            "s3_or_s4_opened": False,
            "validation_subject_s3_reused": False,
            "held_out_test_consulted": False,
            "target_aware_oracle_deployable": False,
        },
    }


__all__ = [
    "FAILURE_SCOPE", "PASS_SCOPE", "actor_residual_pair_indices", "evaluate_gate_checks",
    "pair_bias_from_group_losses", "residual_pair_indices",
    "run_opportunity_residual_gate",
]
