"""S1/S2-only nested-OOF mathematics for the OPPORTUNITY selector gate.

The public entry point consumes verified in-memory train runs and performs no
file, artifact, S3, or S4 I/O.  Its result is deliberately unbound evidence.
"""

from __future__ import annotations

import hashlib
from typing import Mapping, Sequence

import numpy as np

from autorole.train.opportunity_information_model import (
    ML_BOTH_ARMS_CLASS_CODES,
    RidgeSufficientStatistics,
    WeightedRidgeModel,
    class_weights_from_labels,
    fit_weighted_ridge_from_sufficient,
    reporter_pairs,
    weighted_one_hot_mse,
    weighted_ridge_sufficient_statistics,
    window_starts_for_run,
)
from autorole.train.opportunity_information_prepare import (
    RUN_NAMES,
    OpportunityRunRows,
    OpportunityTrainRun,
    materialize_run_rows,
)
from autorole.train.opportunity_selector_model import (
    BID_FEATURE_DIM,
    ScalarBidderModel,
    build_clock_only_bid_feature,
    build_identity_only_bid_feature,
    build_local_bid_feature,
    build_pair_training_design,
    circular_shift_by_run,
    nonzero_run_shifts,
    schedule_sha256,
    teacher_local_minus_pair_utilities,
    teacher_six_pair_row_losses,
)


FAILURE_SCOPE = "reject_v1_shared_additive_scalar_bidder_only"
ARMS = (
    "local", "train_static", "round_robin", "learned", "identity_only",
    "clock_only", "target_aware_oracle",
)


def _canonical_records(data: Sequence[OpportunityTrainRun]) -> tuple[OpportunityTrainRun, ...]:
    records = tuple(data)
    for record in records:
        if not isinstance(record, OpportunityTrainRun):
            raise ValueError("selector input must contain OpportunityTrainRun records")
        record.validate()
    expected = {(subject, name) for subject in (1, 2) for name in RUN_NAMES}
    actual = [(record.subject, record.run_name) for record in records]
    if len(actual) != 12 or set(actual) != expected:
        raise ValueError("selector input must be exactly S1/S2 x six run names")
    order = {name: index for index, name in enumerate(RUN_NAMES)}
    return tuple(sorted(records, key=lambda row: (row.subject, order[row.run_name])))


def nested_fold_membership(data: Sequence[OpportunityTrainRun]) -> dict[str, dict[str, object]]:
    """Expose the frozen 6 outer x 5 inner run-name split for audit."""

    records = _canonical_records(data)
    result = {}
    for held in RUN_NAMES:
        outer = tuple(row for row in records if row.run_name != held)
        result[held] = {
            "held_groups": [row.group_id for row in records if row.run_name == held],
            "outer_fit_groups": [row.group_id for row in outer],
            "inner_fit_groups": {
                teacher: [row.group_id for row in outer if row.run_name != teacher]
                for teacher in RUN_NAMES if teacher != held
            },
        }
    return result


class _DecoderRows:
    """Retain small per-class statistics; rematerialize only the active run rows."""

    def __init__(self, records, classes):
        self.records = {record.group_id: record for record in records}
        self.window_labels = {}
        self.class_statistics = {}
        for record in records:
            run = materialize_run_rows(record)
            self.window_labels[record.group_id] = run.window_labels
            self.class_statistics[record.group_id] = {
                int(code): weighted_ridge_sufficient_statistics(
                    run.design[run.labels == code], run.labels[run.labels == code],
                    classes, np.ones(np.count_nonzero(run.labels == code))
                ) for code in np.unique(run.labels)
            }

    def __getitem__(self, group_id):
        return materialize_run_rows(self.records[group_id])


def _weights(records, rows, classes) -> dict[int, float]:
    labels = np.concatenate([
        rows.window_labels[row.group_id] if isinstance(rows, _DecoderRows)
        else rows[row.group_id].window_labels for row in records
    ])
    if set(labels.tolist()) != set(classes):
        raise ValueError("nested decoder fit does not retain every frozen class")
    return class_weights_from_labels(labels, classes)


def _fit_decoder(records, rows, class_codes, ridge) -> WeightedRidgeModel:
    weights = _weights(records, rows, class_codes)
    parts = []
    for record in records:
        if isinstance(rows, _DecoderRows):
            for code, part in rows.class_statistics[record.group_id].items():
                scale = weights[code]
                parts.append(RidgeSufficientStatistics(
                    part.gram * scale, part.cross * scale, part.row_count,
                    part.weight_sum * scale, part.feature_dim, part.class_codes
                ))
        else:
            run = rows[record.group_id]
            sample = np.asarray([weights[int(label)] for label in run.labels])
            parts.append(weighted_ridge_sufficient_statistics(
                run.design, run.labels, class_codes, sample
            ))
    return fit_weighted_ridge_from_sufficient(RidgeSufficientStatistics.merge(*parts), ridge)


def _model_sha(model) -> str:
    values = np.ascontiguousarray(model.weights, dtype="<f8")
    digest = hashlib.sha256(str(values.shape).encode())
    digest.update(values.tobytes())
    return digest.hexdigest()


def _actor_designs(record: OpportunityTrainRun, feature_kind: str) -> np.ndarray:
    starts = window_starts_for_run(len(record.values))
    result = np.empty((len(starts), 5, 6, BID_FEATURE_DIM), dtype=np.float64)
    builders = {
        "identity": lambda start, index, target, reporter: build_identity_only_bid_feature(
            target=target, reporter=reporter
        ),
        "clock": lambda start, index, target, reporter: build_clock_only_bid_feature(
            target=target, reporter=reporter, window_index=index
        ),
        "local": lambda start, index, target, reporter: build_local_bid_feature(
            record.values[start : start + 64, reporter],
            record.mask[start : start + 64, reporter], target=target, reporter=reporter
        ),
    }
    if feature_kind not in builders:
        raise ValueError("feature kind must be local, identity, or clock")
    for index, start in enumerate(starts):
        for target in range(5):
            features = {
                reporter: builders[feature_kind](start, index, target, reporter)
                for reporter in range(5) if reporter != target
            }
            result[index, target] = build_pair_training_design(
                features, target=target
            ).design
    return result


def actor_pair_indices(
    record: OpportunityTrainRun, bidder: ScalarBidderModel, *, feature_kind: str
) -> np.ndarray:
    """Select one exact-K2 pair index from actor-available inputs only."""

    design = _actor_designs(record, feature_kind)
    scores = bidder.predict(design.reshape(-1, BID_FEATURE_DIM)).reshape(design.shape[:3])
    return np.argmax(scores, axis=2).astype(np.int8)


def round_robin_pair_indices(record: OpportunityTrainRun) -> np.ndarray:
    starts = window_starts_for_run(len(record.values))
    return np.repeat((np.arange(len(starts)) % 6)[:, None], 5, axis=1).astype(np.int8)


def pair_node_schedules(schedules: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    result = {}
    for group, raw in schedules.items():
        indices = np.asarray(raw)
        if (
            indices.ndim != 2
            or indices.shape[1] != 5
            or not np.issubdtype(indices.dtype, np.integer)
            or np.any((indices < 0) | (indices > 5))
        ):
            raise ValueError("pair-index schedule must have shape [windows,5] in [0,5]")
        result[group] = np.asarray([
            [reporter_pairs(target)[int(indices[window, target])] for target in range(5)]
            for window in range(len(indices))
        ], dtype=np.int8)
    return result


def run_local_schedule_shift(schedules: Mapping[str, np.ndarray], *, seed: int):
    shifts = nonzero_run_shifts(schedules, seed=seed)
    return circular_shift_by_run(schedules, shifts), shifts


def _prediction_cube(model, rows: OpportunityRunRows, classes) -> np.ndarray:
    return model.predict(rows.design).reshape(len(rows.window_starts), 5, 7, len(classes))


def _fit_scalar_from_statistics(gram, cross, ridge) -> ScalarBidderModel:
    return ScalarBidderModel(np.linalg.solve(
        gram + ridge * np.eye(BID_FEATURE_DIM), cross
    ))


def _chosen_prediction(cube: np.ndarray, indices: np.ndarray) -> np.ndarray:
    windows = np.arange(len(cube))[:, None]
    targets = np.arange(5)[None, :]
    return cube[windows, targets, np.asarray(indices) + 1]


def _cell_losses(cube, labels, schedules, classes, weights):
    predictions = {"local": cube[:, :, 0]}
    predictions.update({name: _chosen_prediction(cube, indices) for name, indices in schedules.items()})
    return {
        target: {
            name: weighted_one_hot_mse(value[:, target], labels, classes, weights)
            for name, value in predictions.items()
        }
        for target in range(5)
    }


def _train_outer_bidders(outer, held, rows, classes, ridge):
    outer_weights = _weights(outer, rows, classes)
    grams = {kind: np.zeros((BID_FEATURE_DIM, BID_FEATURE_DIM)) for kind in ("local", "identity", "clock")}
    crosses = {kind: np.zeros(BID_FEATURE_DIM) for kind in grams}
    group_pair_losses = {target: {pair: {} for pair in reporter_pairs(target)} for target in range(5)}
    inner_hashes = {}
    for teacher in RUN_NAMES:
        if teacher == held:
            continue
        fit = tuple(row for row in outer if row.run_name != teacher)
        inner_weights = _weights(fit, rows, classes)
        model = _fit_decoder(fit, rows, classes, ridge)
        inner_hashes[teacher] = _model_sha(model)
        for record in (row for row in outer if row.run_name == teacher):
            run = rows[record.group_id]
            cube = _prediction_cube(model, run, classes)
            record_designs = {kind: _actor_designs(record, kind) for kind in grams}
            for target in range(5):
                pair_prediction = cube[:, target, 1:]
                utility = teacher_local_minus_pair_utilities(
                    cube[:, target, 0], pair_prediction, run.window_labels, classes
                )
                sample = np.repeat(
                    [inner_weights[int(label)] for label in run.window_labels], 6
                )
                target_values = utility.reshape(-1)
                for kind in grams:
                    design = record_designs[kind][:, target].reshape(-1, BID_FEATURE_DIM)
                    grams[kind] += design.T @ (sample[:, None] * design)
                    crosses[kind] += design.T @ (sample * target_values)
                for pair_index, pair in enumerate(reporter_pairs(target)):
                    group_pair_losses[target][pair][record.group_id] = weighted_one_hot_mse(
                        pair_prediction[:, pair_index], run.window_labels, classes, outer_weights
                    )
    bidders = {
        kind: _fit_scalar_from_statistics(gram, crosses[kind], ridge)
        for kind, gram in grams.items()
    }
    static = {
        target_node: min(pair_rows, key=lambda pair: (
            float(np.mean(list(pair_rows[pair].values()))), pair
        ))
        for target_node, pair_rows in group_pair_losses.items()
    }
    return bidders, static, outer_weights, inner_hashes


def _relative_gain(reference: float, candidate: float) -> float:
    if not np.isfinite(reference) or not np.isfinite(candidate) or reference <= 0:
        raise ValueError("relative-gain losses must be finite with positive reference")
    return float((reference - candidate) / reference)


def evaluate_gate_checks(metrics: Mapping[str, float], counts: Mapping[str, int]) -> dict[str, bool]:
    thresholds = {
        "learned_relative_gain": (0.03, True),
        "oracle_headroom_recovery_fraction": (0.25, True),
        "adjacent_pair_change_fraction": (0.20, True),
        "gain_over_identity_only": (0.01, True),
        "gain_over_clock_only": (0.01, True),
        "gain_over_schedule_shift_p95": (0.01, True),
        "schedule_shift_retained_positive_gain": (0.50, False),
    }
    checks = {
        key: bool(np.isfinite(metrics.get(key, np.nan)) and (
            metrics[key] >= limit if lower else metrics[key] <= limit
        )) for key, (limit, lower) in thresholds.items()
    }
    checks.update({
        "fold_wins": int(counts.get("fold_wins", -1)) >= 4,
        "run_wins": int(counts.get("run_wins", -1)) >= 8,
        "cell_wins": int(counts.get("cell_wins", -1)) >= 36,
    })
    checks["all"] = all(checks.values())
    return checks


def _input_sha(records) -> str:
    digest = hashlib.sha256()
    for record in records:
        digest.update(f"{record.group_id}:{record.source_sha256}".encode())
        for array in (record.values, record.mask, record.labels):
            values = np.ascontiguousarray(array)
            digest.update(str(values.shape).encode())
            digest.update(values.dtype.str.encode())
            digest.update(values.tobytes())
    return digest.hexdigest()


def _occupancy(schedules):
    result = {}
    for target in range(5):
        pairs = reporter_pairs(target)
        counts = np.zeros(6, dtype=np.int64)
        for values in schedules.values():
            counts += np.bincount(values[:, target], minlength=6)
        fractions = counts / counts.sum()
        result[str(target)] = {
            "counts": {f"{a}-{b}": int(counts[i]) for i, (a, b) in enumerate(pairs)},
            "fractions": {f"{a}-{b}": float(fractions[i]) for i, (a, b) in enumerate(pairs)},
            "max_fraction_spread": float(fractions.max() - fractions.min()),
        }
    return result


def run_opportunity_selector_gate(
    data: Sequence[OpportunityTrainRun], *, ridge: float = 1e-3,
    schedule_shift_seed: int = 73, schedule_shift_replicates: int = 256,
) -> dict[str, object]:
    """Run the fixed train-domain nested-OOF feasibility computation in memory."""

    records = _canonical_records(data)
    integer_seed = isinstance(schedule_shift_seed, (int, np.integer)) and not isinstance(schedule_shift_seed, (bool, np.bool_))
    integer_replicates = isinstance(schedule_shift_replicates, (int, np.integer)) and not isinstance(schedule_shift_replicates, (bool, np.bool_))
    if ridge != 1e-3 or not integer_seed or not integer_replicates or schedule_shift_seed != 73 or schedule_shift_replicates != 256:
        raise ValueError("selector ridge/schedule-shift seed/replicate count are frozen")
    if any(len(window_starts_for_run(len(record.values))) < 2 for record in records):
        raise ValueError("nonzero run-local schedule shift requires at least two windows per run")
    classes = ML_BOTH_ARMS_CLASS_CODES
    rows = _DecoderRows(records, classes)
    schedules = {name: {} for name in ARMS if name != "local"}
    cells, decoder_context, model_hashes = [], {}, {"outer": {}, "inner": {}, "bidder": {}}
    for held in RUN_NAMES:
        outer = tuple(row for row in records if row.run_name != held)
        held_rows = tuple(row for row in records if row.run_name == held)
        bidders, static, weights, inner_hashes = _train_outer_bidders(outer, held, rows, classes, ridge)
        decoder = _fit_decoder(outer, rows, classes, ridge)
        model_hashes["outer"][held], model_hashes["inner"][held] = _model_sha(decoder), inner_hashes
        model_hashes["bidder"][held] = {kind: _model_sha(model) for kind, model in bidders.items()}
        for record in held_rows:
            run, group = rows[record.group_id], record.group_id
            cube = _prediction_cube(decoder, run, classes)
            learned = {}
            for name, kind in (("learned", "local"), ("identity_only", "identity"), ("clock_only", "clock")):
                design = _actor_designs(record, kind)
                learned[name] = np.argmax(bidders[kind].predict(
                    design.reshape(-1, BID_FEATURE_DIM)
                ).reshape(design.shape[:3]), axis=2).astype(np.int8)
            static_indices = np.repeat(np.asarray([
                reporter_pairs(target).index(static[target]) for target in range(5)
            ])[None, :], len(run.window_starts), axis=0).astype(np.int8)
            pair_losses = np.stack([
                teacher_six_pair_row_losses(cube[:, target, 1:], run.window_labels, classes)
                for target in range(5)
            ], axis=1)
            run_schedules = {
                "train_static": static_indices,
                "round_robin": round_robin_pair_indices(record),
                **learned,
                "target_aware_oracle": np.argmin(pair_losses, axis=2).astype(np.int8),
            }
            for name, values in run_schedules.items():
                schedules[name][group] = values
            losses = _cell_losses(cube, run.window_labels, run_schedules, classes, weights)
            decoder_context[group] = (cube, run.window_labels, weights)
            cells.extend({"group": group, "fold": held, "target": target, "losses": loss}
                         for target, loss in losses.items())
    metrics_by_arm = {name: float(np.mean([cell["losses"][name] for cell in cells])) for name in ARMS}
    reference_arm = min(("local", "train_static", "round_robin"), key=lambda name: (metrics_by_arm[name], name))
    reference = metrics_by_arm[reference_arm]
    learned_gain = _relative_gain(reference, metrics_by_arm["learned"])
    oracle_gain = _relative_gain(reference, metrics_by_arm["target_aware_oracle"])
    run_metrics = {group: {name: float(np.mean([cell["losses"][name] for cell in cells if cell["group"] == group])) for name in ARMS} for group in sorted(decoder_context)}
    fold_metrics = {fold: {name: float(np.mean([cell["losses"][name] for cell in cells if cell["fold"] == fold])) for name in ARMS} for fold in RUN_NAMES}
    changes = sum(int(np.count_nonzero(values[1:] != values[:-1])) for values in schedules["learned"].values())
    opportunities = sum((len(values) - 1) * 5 for values in schedules["learned"].values())
    shift_gains, schedule_shifts, shift_hashes = [], [], []
    for replicate in range(schedule_shift_replicates):
        shifted, shifts = run_local_schedule_shift(
            schedules["learned"], seed=schedule_shift_seed + replicate
        )
        shifted_cells = []
        for group, indices in shifted.items():
            cube, labels, weights = decoder_context[group]
            shifted_cells.extend(
                _cell_losses(cube, labels, {"shifted": indices}, classes, weights)[target]["shifted"]
                for target in range(5)
            )
        shift_gains.append(_relative_gain(reference, float(np.mean(shifted_cells))))
        schedule_shifts.append(shifts)
        shift_hashes.append(schedule_sha256(shifted))
    shift_p95 = float(np.percentile(shift_gains, 95, method="linear"))
    identity_gain = _relative_gain(reference, metrics_by_arm["identity_only"])
    clock_gain = _relative_gain(reference, metrics_by_arm["clock_only"])
    metrics = {
        "learned_relative_gain": learned_gain,
        "oracle_relative_gain": oracle_gain,
        "identity_only_relative_gain": identity_gain,
        "clock_only_relative_gain": clock_gain,
        "oracle_headroom_recovery_fraction": float(learned_gain / oracle_gain) if oracle_gain > 0 else 0.0,
        "adjacent_pair_change_fraction": float(changes / opportunities),
        "gain_over_identity_only": learned_gain - identity_gain,
        "gain_over_clock_only": learned_gain - clock_gain,
        "schedule_shift_gain_p95": shift_p95,
        "gain_over_schedule_shift_p95": learned_gain - shift_p95,
        "schedule_shift_retained_positive_gain": max(0.0, shift_p95) / max(abs(learned_gain), np.finfo(float).eps),
    }
    counts = {
        "outer_folds": 6, "subject_runs": 12,
        "correlated_subject_run_target_groups": 60,
        "fold_wins": sum(fold_metrics[fold]["learned"] < fold_metrics[fold][reference_arm] for fold in RUN_NAMES),
        "run_wins": sum(row["learned"] < row[reference_arm] for row in run_metrics.values()),
        "cell_wins": sum(cell["losses"]["learned"] < cell["losses"][reference_arm] for cell in cells),
        "adjacent_changes": changes, "adjacent_change_opportunities": opportunities,
        "schedule_shift_replicates": schedule_shift_replicates,
    }
    checks = evaluate_gate_checks(metrics, counts)
    return {
        "schema": "autorole.opportunity-selector-result.unbound.v1",
        "evidence_scope": "in_memory_s1_s2_nested_oof_unbound",
        "unbound_outcome": "PASS" if checks["all"] else "FAIL",
        "unbound_scope_action": (
            "allow_freeze_full_s1_s2_selector_and_q7_bid_parity_before_one_shot_s4"
            if checks["all"] else FAILURE_SCOPE
        ),
        "metrics_by_arm": metrics_by_arm, "metrics": metrics,
        "reference_arm": reference_arm, "counts": counts, "checks": checks,
        "cell_metrics": cells, "run_metrics": run_metrics, "fold_metrics": fold_metrics,
        "nested_membership": nested_fold_membership(records),
        "schedule_pair_indices_by_arm": {name: {group: values.tolist() for group, values in by_group.items()} for name, by_group in schedules.items()},
        "schedule_sha256_by_arm": {name: schedule_sha256(values) for name, values in schedules.items()},
        "pair_index_contract_by_target": {
            str(target): [list(pair) for pair in reporter_pairs(target)] for target in range(5)
        },
        "learned_pair_occupancy_by_target": _occupancy(schedules["learned"]),
        "schedule_temporal_shift": {
            "seed": schedule_shift_seed,
            "gains": shift_gains,
            "run_shifts": schedule_shifts,
            "schedule_sha256": shift_hashes,
            "input_state_was_shifted": False,
        },
        "hashes": {"input_trace_sha256": _input_sha(records), "models": model_hashes},
        "budget": {"candidates_per_target": 4, "selected_payload_reporters_k": 2,
                   "accounting_unit": "per_target_counterfactual_window",
                   "simultaneous_five_target_network_multiplier": 5,
                   "task_dependent_bid_scalars_per_window": 4,
                   "selected_pair_control_fields_per_window": 1,
                   "selected_payload_scalars_per_window": 1664,
                   "selected_payload_mask_bits_per_window": 1664,
                   "decoder_forwards_per_window": 1, "retries_or_fallback": 0,
                   "all_candidates_sense_and_summarize_current_window": True,
                   "static_and_round_robin_reserve_same_logical_bid_slots": True,
                   "actual_selection_compute_equal": False,
                   "compute_airtime_or_energy_equality_claim": False},
        "scientific_flags": {
            "local_observation_schedule": True, "target_aware_oracle_deployable": False,
            "correlated_groups_are_independent": False,
            "additive_scalar_can_represent_pair_synergy": False,
            "failure_scope": FAILURE_SCOPE, "s3_or_s4_opened": False,
            "validation_subject_s3_reused": False, "held_out_test_consulted": False,
        },
    }


__all__ = [
    "FAILURE_SCOPE", "actor_pair_indices", "evaluate_gate_checks",
    "nested_fold_membership", "pair_node_schedules", "round_robin_pair_indices",
    "run_local_schedule_shift", "run_opportunity_selector_gate",
]
