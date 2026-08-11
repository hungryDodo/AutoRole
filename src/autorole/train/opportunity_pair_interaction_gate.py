"""S1/S2-only nested-OOF pair-interaction selector gate v3.

This module consumes verified in-memory train runs, performs no file I/O, and
returns unbound evidence.  Every selector fit excludes the outer-held run name;
each privileged teacher decoder also excludes its own run name.
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
from typing import Sequence

import numpy as np

import autorole.train.opportunity_selector_gate as base
from autorole.train.opportunity_information_model import (
    ML_BOTH_ARMS_CLASS_CODES,
    reporter_pairs,
    weighted_one_hot_mse,
    window_starts_for_run,
)
from autorole.train.opportunity_information_prepare import OpportunityTrainRun, RUN_NAMES
from autorole.train.opportunity_pair_interaction_fit import (
    BilinearFitResult,
    PairInteractionTrainingRows,
    fit_static_anchored_bilinear,
)
from autorole.train.opportunity_pair_interaction_model import (
    StaticAnchoredBilinearModel,
)
from autorole.train.opportunity_pair_interaction_reporting import (
    aggregate_pair_interaction,
)
from autorole.train.opportunity_residual_gate import pair_bias_from_group_losses
from autorole.train.opportunity_residual_model import (
    PairBias,
    residual_training_targets,
)
from autorole.train.opportunity_selector_model import (
    BID_FEATURE_DIM,
    REPORTER_ID_SLICE,
    TARGET_ID_SLICE,
    build_clock_only_bid_feature,
    build_identity_only_bid_feature,
    build_local_bid_feature,
    schedule_sha256,
    teacher_local_minus_pair_utilities,
    teacher_six_pair_row_losses,
)


FAILURE_SCOPE = "stop_opportunity_dynamic_selector_route_without_s3_s4"
PASS_SCOPE = "allow_only_source_bound_lifecycle_freeze_for_pair_interaction_v3_review"
ARMS = base.ARMS
evaluate_gate_checks = base.evaluate_gate_checks


def actor_pair_endpoint_features(
    record: OpportunityTrainRun, *, feature_kind: str
) -> np.ndarray:
    """Return canonical left/right actor features for every window/target/pair."""

    record.validate()
    starts = window_starts_for_run(len(record.values))
    endpoints = np.empty(
        (len(starts), 5, 6, 2, BID_FEATURE_DIM), dtype=np.float64
    )
    if feature_kind not in {"local", "identity", "clock"}:
        raise ValueError("feature kind must be local, identity, or clock")
    for window_index, start in enumerate(starts):
        for target in range(5):
            features = {}
            for reporter in range(5):
                if reporter == target:
                    continue
                if feature_kind == "local":
                    feature = build_local_bid_feature(
                        record.values[start : start + 64, reporter],
                        record.mask[start : start + 64, reporter],
                        target=target,
                        reporter=reporter,
                    )
                elif feature_kind == "identity":
                    feature = build_identity_only_bid_feature(
                        target=target, reporter=reporter
                    )
                else:
                    feature = build_clock_only_bid_feature(
                        target=target,
                        reporter=reporter,
                        window_index=window_index,
                    )
                features[reporter] = feature
            for pair_index, (left, right) in enumerate(reporter_pairs(target)):
                endpoints[window_index, target, pair_index, 0] = features[left]
                endpoints[window_index, target, pair_index, 1] = features[right]
    return endpoints


def _validate_endpoint_identities(endpoints: np.ndarray) -> np.ndarray:
    values = np.asarray(endpoints, dtype=np.float64)
    if (
        values.ndim != 5
        or values.shape[1:] != (5, 6, 2, BID_FEATURE_DIM)
        or not len(values)
        or not np.all(np.isfinite(values))
    ):
        raise ValueError("pair endpoints must have finite [windows,5,6,2,62] shape")
    eye = np.eye(5, dtype=np.float64)
    for target in range(5):
        for pair_index, pair in enumerate(reporter_pairs(target)):
            rows = values[:, target, pair_index]
            if not np.array_equal(
                rows[:, :, TARGET_ID_SLICE],
                np.broadcast_to(eye[target], rows[:, :, TARGET_ID_SLICE].shape),
            ):
                raise ValueError("pair endpoint target identity drifted")
            for endpoint, reporter in enumerate(pair):
                if not np.array_equal(
                    rows[:, endpoint, REPORTER_ID_SLICE],
                    np.broadcast_to(
                        eye[reporter], rows[:, endpoint, REPORTER_ID_SLICE].shape
                    ),
                ):
                    raise ValueError("pair endpoint reporter identity drifted")
    return values


def bilinear_pair_indices(
    endpoints: np.ndarray, model: StaticAnchoredBilinearModel
) -> np.ndarray:
    """Enumerate all six edges and return one canonical exact-K2 pair index."""

    if not isinstance(model, StaticAnchoredBilinearModel):
        raise ValueError("model must be StaticAnchoredBilinearModel")
    values = _validate_endpoint_identities(endpoints)
    embedded = values @ model.embedding_model.weights
    scores = np.einsum(
        "wtpi,tij,wtpj->wtp",
        embedded[:, :, :, 0],
        model.interaction.matrices,
        embedded[:, :, :, 1],
    )
    scores += model.pair_bias.values[None, :, :]
    return np.argmax(scores, axis=2).astype(np.int8)


def actor_bilinear_pair_indices(
    record: OpportunityTrainRun,
    model: StaticAnchoredBilinearModel,
    *,
    feature_kind: str,
) -> np.ndarray:
    return bilinear_pair_indices(
        actor_pair_endpoint_features(record, feature_kind=feature_kind), model
    )


def bilinear_model_sha256(model: StaticAnchoredBilinearModel) -> str:
    if not isinstance(model, StaticAnchoredBilinearModel):
        raise ValueError("model must be StaticAnchoredBilinearModel")
    digest = hashlib.sha256()
    for array in (
        model.pair_bias.values,
        model.embedding_model.weights,
        model.interaction.matrices,
    ):
        values = np.ascontiguousarray(array, dtype="<f8")
        digest.update(str(values.shape).encode("ascii"))
        digest.update(values.tobytes())
    return digest.hexdigest()


def _outer_teacher_context(outer, held, rows, classes, ridge):
    outer_groups = tuple(record.group_id for record in outer)
    if len(outer_groups) != 10 or any(record.run_name == held for record in outer):
        raise ValueError("bilinear outer fold must contain ten non-held groups")
    outer_weights = base._weights(outer, rows, classes)
    losses = {
        target: {pair: {} for pair in reporter_pairs(target)} for target in range(5)
    }
    cubes, inner_hashes, inner_weights = {}, {}, {}
    inner_membership = {}
    for teacher in RUN_NAMES:
        if teacher == held:
            continue
        fit = tuple(record for record in outer if record.run_name != teacher)
        if len(fit) != 8:
            raise ValueError("bilinear inner fold must exclude held and teacher names")
        inner_membership[teacher] = [record.group_id for record in fit]
        inner_weights[teacher] = base._weights(fit, rows, classes)
        decoder = base._fit_decoder(fit, rows, classes, ridge)
        inner_hashes[teacher] = base._model_sha(decoder)
        for record in (row for row in outer if row.run_name == teacher):
            run = rows[record.group_id]
            cube = base._prediction_cube(decoder, run, classes)
            cubes[record.group_id] = cube
            for target in range(5):
                for pair_index, pair in enumerate(reporter_pairs(target)):
                    losses[target][pair][record.group_id] = weighted_one_hot_mse(
                        cube[:, target, pair_index + 1],
                        run.window_labels,
                        classes,
                        outer_weights,
                    )
    pair_bias, static = pair_bias_from_group_losses(losses, outer_groups)
    provenance = {
        "pair_bias_formula": "negative_outer_fit_nested_oof_group_macro_pair_loss",
        "outer_fit_groups": list(outer_groups),
        "inner_fit_groups": inner_membership,
        "bidder_class_weights_by_teacher": {
            teacher: {str(code): value for code, value in weights.items()}
            for teacher, weights in inner_weights.items()
        },
    }
    return (
        pair_bias,
        static,
        outer_weights,
        inner_hashes,
        inner_weights,
        cubes,
        provenance,
    )


def _interaction_training_rows(
    outer,
    held,
    rows,
    classes,
    pair_bias,
    inner_weights,
    cubes,
    feature_kind,
) -> PairInteractionTrainingRows:
    left, right, targets, left_ids, right_ids, utilities, weights = (
        [] for _ in range(7)
    )
    target_template = np.repeat(np.arange(5, dtype=np.int64), 6)
    left_template = np.asarray(
        [pair[0] for target in range(5) for pair in reporter_pairs(target)],
        dtype=np.int64,
    )
    right_template = np.asarray(
        [pair[1] for target in range(5) for pair in reporter_pairs(target)],
        dtype=np.int64,
    )
    for teacher in RUN_NAMES:
        if teacher == held:
            continue
        for record in sorted(
            (row for row in outer if row.run_name == teacher),
            key=lambda row: row.subject,
        ):
            run = rows[record.group_id]
            cube = cubes[record.group_id]
            endpoints = actor_pair_endpoint_features(record, feature_kind=feature_kind)
            residual = np.empty(endpoints.shape[:3], dtype=np.float64)
            for target in range(5):
                utility = teacher_local_minus_pair_utilities(
                    cube[:, target, 0],
                    cube[:, target, 1:],
                    run.window_labels,
                    classes,
                )
                residual[:, target] = residual_training_targets(
                    utility, pair_bias, target=target
                )
            pair_rows = endpoints.reshape(-1, 2, BID_FEATURE_DIM)
            window_count = len(endpoints)
            left.append(pair_rows[:, 0])
            right.append(pair_rows[:, 1])
            targets.append(np.tile(target_template, window_count))
            left_ids.append(np.tile(left_template, window_count))
            right_ids.append(np.tile(right_template, window_count))
            utilities.append(residual.reshape(-1))
            window_weights = np.asarray(
                [inner_weights[teacher][int(label)] for label in run.window_labels],
                dtype=np.float64,
            )
            weights.append(np.repeat(window_weights, 30))
    return PairInteractionTrainingRows(
        left_features=np.concatenate(left),
        right_features=np.concatenate(right),
        target_nodes=np.concatenate(targets),
        left_reporters=np.concatenate(left_ids),
        right_reporters=np.concatenate(right_ids),
        residual_utility=np.concatenate(utilities),
        sample_weights=np.concatenate(weights),
    )


def train_outer_bilinear_models(outer, held, rows, classes, ridge):
    context = _outer_teacher_context(outer, held, rows, classes, ridge)
    bias, static, outer_weights, inner_hashes, inner_weights, cubes, provenance = context
    models: dict[str, BilinearFitResult] = {}
    for kind in ("local", "identity", "clock"):
        training_rows = _interaction_training_rows(
            outer, held, rows, classes, bias, inner_weights, cubes, kind
        )
        models[kind] = fit_static_anchored_bilinear(training_rows, bias)
    provenance["row_order"] = (
        "run_name_then_subject_then_window_then_target_then_canonical_pair"
    )
    provenance["fit_diagnostics_by_kind"] = {
        kind: asdict(result.diagnostics) for kind, result in models.items()
    }
    return models, bias, static, outer_weights, inner_hashes, provenance


def run_opportunity_pair_interaction_gate(
    data: Sequence[OpportunityTrainRun],
    *,
    ridge: float = 1e-3,
    schedule_shift_seed: int = 73,
    schedule_shift_replicates: int = 256,
) -> dict[str, object]:
    records = base._canonical_records(data)
    if (
        ridge != 1e-3
        or isinstance(schedule_shift_seed, (bool, np.bool_))
        or not isinstance(schedule_shift_seed, (int, np.integer))
        or schedule_shift_seed != 73
        or isinstance(schedule_shift_replicates, (bool, np.bool_))
        or not isinstance(schedule_shift_replicates, (int, np.integer))
        or schedule_shift_replicates != 256
    ):
        raise ValueError("pair-interaction gate parameters are frozen")
    if any(len(window_starts_for_run(len(record.values))) < 2 for record in records):
        raise ValueError("pair-interaction gate requires two windows per run")
    classes = ML_BOTH_ARMS_CLASS_CODES
    rows = base._DecoderRows(records, classes)
    schedules = {arm: {} for arm in ARMS if arm != "local"}
    cells, context, biases, provenance = [], {}, {}, {}
    hashes = {"outer": {}, "inner": {}, "bilinear": {}, "pair_bias": {}}
    for held in RUN_NAMES:
        outer = tuple(record for record in records if record.run_name != held)
        trained = train_outer_bilinear_models(
            outer, held, rows, classes, ridge
        )
        models, bias, static, class_weights, inner, source = trained
        decoder = base._fit_decoder(outer, rows, classes, ridge)
        biases[held], provenance[held] = bias.values.tolist(), source
        hashes["outer"][held], hashes["inner"][held] = (
            base._model_sha(decoder), inner
        )
        hashes["bilinear"][held] = {
            kind: bilinear_model_sha256(result.model)
            for kind, result in models.items()
        }
        hashes["pair_bias"][held] = hashlib.sha256(
            np.ascontiguousarray(bias.values, dtype="<f8").tobytes()
        ).hexdigest()
        for record in (row for row in records if row.run_name == held):
            run, group = rows[record.group_id], record.group_id
            cube = base._prediction_cube(decoder, run, classes)
            selected = {
                arm: actor_bilinear_pair_indices(
                    record, models[kind].model, feature_kind=kind
                )
                for arm, kind in (
                    ("learned", "local"),
                    ("identity_only", "identity"),
                    ("clock_only", "clock"),
                )
            }
            static_row = np.asarray(
                [reporter_pairs(target).index(static[target]) for target in range(5)],
                dtype=np.int8,
            )
            static_indices = np.repeat(
                static_row[None, :], len(run.window_starts), axis=0
            )
            pair_losses = np.stack(
                [
                    teacher_six_pair_row_losses(
                        cube[:, target, 1:], run.window_labels, classes
                    )
                    for target in range(5)
                ],
                axis=1,
            )
            run_schedules = {
                "train_static": static_indices,
                "round_robin": base.round_robin_pair_indices(record),
                **selected,
                "target_aware_oracle": np.argmin(pair_losses, axis=2).astype(np.int8),
            }
            for arm, values in run_schedules.items():
                schedules[arm][group] = values
            losses = base._cell_losses(
                cube, run.window_labels, run_schedules, classes, class_weights
            )
            cells.extend(
                {"group": group, "fold": held, "target": target, "losses": row}
                for target, row in losses.items()
            )
            context[group] = (cube, run.window_labels, class_weights)
    aggregated = aggregate_pair_interaction(
        cells, schedules, context, schedule_shift_seed, schedule_shift_replicates
    )
    arm_metrics, metrics, counts, reference, run_metrics, fold_metrics, shift = aggregated
    checks = evaluate_gate_checks(metrics, counts)
    return {
        "schema": "autorole.opportunity-pair-interaction-result.unbound.v3",
        "evidence_scope": "in_memory_s1_s2_nested_oof_pair_interaction_unbound_v3",
        "unbound_outcome": "PASS" if checks["all"] else "FAIL",
        "unbound_scope_action": PASS_SCOPE if checks["all"] else FAILURE_SCOPE,
        "metrics_by_arm": arm_metrics,
        "metrics": metrics,
        "reference_arm": reference,
        "counts": counts,
        "checks": checks,
        "cell_metrics": cells,
        "run_metrics": run_metrics,
        "fold_metrics": fold_metrics,
        "nested_membership": base.nested_fold_membership(records),
        "pair_bias_by_fold": biases,
        "training_provenance_by_fold": provenance,
        "schedule_pair_indices_by_arm": {
            arm: {group: values.tolist() for group, values in by_group.items()}
            for arm, by_group in schedules.items()
        },
        "schedule_sha256_by_arm": {
            arm: schedule_sha256(by_group) for arm, by_group in schedules.items()
        },
        "pair_index_contract_by_target": {
            str(target): [list(pair) for pair in reporter_pairs(target)]
            for target in range(5)
        },
        "learned_pair_occupancy_by_target": base._occupancy(schedules["learned"]),
        "schedule_temporal_shift": shift,
        "hashes": {
            "input_trace_sha256": base._input_sha(records),
            "models": hashes,
        },
        "budget": {
            "accounting_unit": "per_target_counterfactual_window",
            "simultaneous_five_target_network_multiplier": 5,
            "candidates_per_target": 4,
            "selected_payload_reporters_k": 2,
            "task_dependent_bid_scalars_per_window": 8,
            "selected_pair_control_fields_per_window": 1,
            "target_pair_bias_constants": 30,
            "target_interaction_unique_constants": 15,
            "reporter_embedding_shared_weight_parameters": 124,
            "reporter_embedding_linear_map_shape": [62, 2],
            "reporter_embedding_scalar_dot_products_per_candidate_per_target": 2,
            "reporter_embedding_multiply_accumulate_terms_per_candidate_per_target": 124,
            "reporter_embedding_multiply_accumulate_terms_per_target_window": 496,
            "target_pair_edges_evaluated_per_window": 6,
            "selected_payload_scalars_per_window": 1664,
            "selected_payload_mask_bits_per_window": 1664,
            "decoder_forwards_per_window": 1,
            "communication_equal_to_v1_v2": False,
            "payload_data_equal_to_v1_v2": True,
            "target_selection_compute_equal_to_v1_v2": False,
            "compute_airtime_or_energy_equality_claim": False,
            "all_candidates_sense_and_summarize_current_window": True,
            "sensing_or_early_compute_gating_claim": False,
        },
        "scientific_flags": {
            "post_v1_v2_exploratory": True,
            "local_observation_schedule": True,
            "target_aware_oracle_deployable": False,
            "correlated_groups_are_independent": False,
            "input_declared_s1_s2_subjects_only": True,
            "input_subject_run_contract": "exactly_s1_s2_x_six_run_names",
            "core_performed_file_io": False,
            "source_archive_access_attested_by_unbound_core": False,
            "lifecycle_must_attest_s3_s4_and_test_access": True,
            "historical_v1_v2_ablation_metrics_recomputed": False,
            "negative_result_scope": (
                "frozen_two_dimensional_bilinear_representation_and_fit_protocol_only"
            ),
            "failure_proves_all_pair_interaction_selectors_unrealizable": False,
            "failure_scope": FAILURE_SCOPE,
        },
    }


__all__ = [
    "FAILURE_SCOPE",
    "PASS_SCOPE",
    "actor_bilinear_pair_indices",
    "actor_pair_endpoint_features",
    "bilinear_model_sha256",
    "bilinear_pair_indices",
    "evaluate_gate_checks",
    "run_opportunity_pair_interaction_gate",
    "train_outer_bilinear_models",
]
