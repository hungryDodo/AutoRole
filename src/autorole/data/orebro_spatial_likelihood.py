"""Run the paired Örebro calibration, likelihood, and control root-cause matrix."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Iterable, Mapping

import numpy as np

from autorole.data.orebro_3dsen import NODE_IDS, Orebro3DSENData, OrebroExperiment
from autorole.data.orebro_event_features import (
    OrebroSignalBlock,
    build_signal_blocks,
    feature_values,
)
from autorole.data.orebro_event_pilot import _release_indices
from autorole.data.orebro_spatial_likelihood_config import (
    FEATURES,
    TEST_IDS,
    TRAIN_IDS,
    VALIDATION_IDS,
    WINDOWS,
    validate_orebro_spatial_likelihood_config,
)
from autorole.data.orebro_spatial_likelihood_evaluation import (
    evaluate_orebro_spatial_likelihood,
)
from autorole.data.orebro_spatial_likelihood_models import (
    CandidateSpec,
    ControlSpec,
    candidate_predictions,
    candidate_specs,
    control_predictions,
    control_specs,
    exact_source_balanced_static_subset,
    fit_calibration_and_model,
    model_summary,
    prediction_metrics,
    source_cell_balanced_error,
    work_summary,
)


def _build_assets(
    experiments: tuple[OrebroExperiment, ...], config: Mapping[str, Any],
) -> tuple[
    dict[tuple[int, int], tuple[OrebroSignalBlock, ...]],
    dict[tuple[int, str, int, float | None], np.ndarray],
]:
    extraction = config["feature_extraction"]
    thresholds = tuple(float(value) for value in extraction["bout_threshold_grid_ppm_per_s"])
    blocks = {
        (experiment.condition.experiment_id, window): build_signal_blocks(
            experiment,
            window_seconds=window,
            minimum_sample_coverage=float(extraction["minimum_sample_coverage"]),
            raw_half_life_s=float(extraction["raw_ewma_half_life_s"]),
            derivative_half_life_s=float(extraction["derivative_ewma_half_life_s"]),
        )
        for experiment in experiments
        for window in WINDOWS
    }
    values = {}
    for experiment in experiments:
        identifier = experiment.condition.experiment_id
        for feature in FEATURES:
            for window in WINDOWS:
                local_blocks = blocks[(identifier, window)]
                local_thresholds = thresholds if feature == "bout_frequency" else (None,)
                for threshold in local_thresholds:
                    matrix = np.asarray([
                        feature_values(
                            block,
                            feature,
                            bout_threshold=0.0 if threshold is None else threshold,
                            variance_weight=0.5,
                        )
                        for block in local_blocks
                    ])
                    if matrix.shape != (len(local_blocks), len(NODE_IDS)):
                        raise ValueError("Örebro feature matrix shape changed")
                    values[(identifier, feature, window, threshold)] = matrix
    return blocks, values


def _select_bout_threshold(
    fit_experiments: tuple[OrebroExperiment, ...],
    window: int,
    blocks: Mapping[tuple[int, int], tuple[OrebroSignalBlock, ...]],
    values: Mapping[tuple[int, str, int, float | None], np.ndarray],
    config: Mapping[str, Any],
) -> float:
    candidates = []
    for threshold in config["feature_extraction"]["bout_threshold_grid_ppm_per_s"]:
        errors = {}
        for experiment in fit_experiments:
            identifier = experiment.condition.experiment_id
            local_blocks = blocks[(identifier, window)]
            matrix = values[(identifier, "bout_frequency", window, float(threshold))]
            metrics = prediction_metrics(
                experiment, local_blocks, np.argmax(matrix, axis=1).astype(np.int64)
            )
            errors[identifier] = float(metrics["mean_grid_error"])
        candidates.append((
            source_cell_balanced_error(fit_experiments, errors), float(threshold)
        ))
    return min(candidates)[1]


def _maps_for_spec(
    spec: CandidateSpec | ControlSpec,
    experiments: tuple[OrebroExperiment, ...],
    fit_experiments: tuple[OrebroExperiment, ...],
    blocks: Mapping[tuple[int, int], tuple[OrebroSignalBlock, ...]],
    values: Mapping[tuple[int, str, int, float | None], np.ndarray],
    config: Mapping[str, Any],
) -> tuple[dict[int, tuple[OrebroSignalBlock, ...]], dict[int, np.ndarray], float | None]:
    threshold = (
        _select_bout_threshold(fit_experiments, spec.window_seconds, blocks, values, config)
        if spec.feature == "bout_frequency" else None
    )
    return (
        {
            item.condition.experiment_id: blocks[
                (item.condition.experiment_id, spec.window_seconds)
            ]
            for item in experiments
        },
        {
            item.condition.experiment_id: values[
                (item.condition.experiment_id, spec.feature, spec.window_seconds, threshold)
            ]
            for item in experiments
        },
        threshold,
    )


def _case(
    experiment: OrebroExperiment,
    blocks: tuple[OrebroSignalBlock, ...],
    predictions: np.ndarray,
    spec: CandidateSpec | ControlSpec,
    **extra: object,
) -> dict[str, Any]:
    return {
        **prediction_metrics(experiment, blocks, predictions),
        "work": work_summary(spec, blocks),
        **extra,
    }


def _aggregate(
    identity: str,
    spec: CandidateSpec | ControlSpec,
    experiments: tuple[OrebroExperiment, ...],
    rows: list[dict[str, Any]],
    **extra: object,
) -> dict[str, Any]:
    errors = {int(row["experiment_id"]): float(row["mean_grid_error"]) for row in rows}
    if len(errors) != len(experiments):
        raise ValueError("Örebro mechanism result has a duplicate or missing experiment")
    work_keys = ("sensing_samples", "report_payload_bytes", "compute_proxy_ops")
    return {
        "identity": identity,
        "spec": asdict(spec),
        "source_cell_balanced_mean_grid_error": source_cell_balanced_error(
            experiments, errors
        ),
        "equal_experiment_mean_grid_error": float(np.mean(list(errors.values()))),
        "mean_exact_cell_accuracy": float(np.mean([
            row["exact_cell_accuracy"] for row in rows
        ])),
        "mean_early_release_grid_error": float(np.mean([
            row["early_release_mean_grid_error"] for row in rows
        ])),
        "mean_late_release_grid_error": float(np.mean([
            row["late_release_mean_grid_error"] for row in rows
        ])),
        "experiments": rows,
        "work": {
            key: int(sum(int(row["work"][key]) for row in rows)) for key in work_keys
        },
        **extra,
    }


def _candidate_matrix(
    train: tuple[OrebroExperiment, ...],
    validation: tuple[OrebroExperiment, ...],
    all_experiments: tuple[OrebroExperiment, ...],
    blocks: Mapping[tuple[int, int], tuple[OrebroSignalBlock, ...]],
    values: Mapping[tuple[int, str, int, float | None], np.ndarray],
    config: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    specs = candidate_specs()
    by_base: dict[tuple[object, ...], list[CandidateSpec]] = {}
    for spec in specs:
        key = (spec.feature, spec.window_seconds, spec.calibration, spec.spatial_model)
        by_base.setdefault(key, []).append(spec)
    cross_cases: dict[str, list[dict[str, Any]]] = {spec.identity: [] for spec in specs}
    validation_rows: list[dict[str, Any]] = []
    for local_specs in by_base.values():
        exemplar = local_specs[0]
        for held in train:
            inner = tuple(item for item in train if item is not held)
            block_map, value_map, threshold = _maps_for_spec(
                exemplar, all_experiments, inner, blocks, values, config
            )
            calibration, model, calibrated = fit_calibration_and_model(
                exemplar,
                inner,
                block_map,
                value_map,
                config["calibration"],
            )
            identifier = held.condition.experiment_id
            for spec in local_specs:
                predictions = candidate_predictions(calibrated[identifier], spec, model)
                cross_cases[spec.identity].append(_case(
                    held,
                    block_map[identifier],
                    predictions,
                    spec,
                    fit_model=model_summary(calibration, model),
                    fit_experiment_ids=[
                        item.condition.experiment_id for item in inner
                    ],
                    fitted_bout_threshold_ppm_per_s=threshold,
                ))
        block_map, value_map, threshold = _maps_for_spec(
            exemplar, all_experiments, train, blocks, values, config
        )
        calibration, model, calibrated = fit_calibration_and_model(
            exemplar,
            train,
            block_map,
            value_map,
            config["calibration"],
        )
        for spec in local_specs:
            rows = []
            for experiment in validation:
                identifier = experiment.condition.experiment_id
                rows.append(_case(
                    experiment,
                    block_map[identifier],
                    candidate_predictions(calibrated[identifier], spec, model),
                    spec,
                ))
            validation_rows.append(_aggregate(
                spec.identity,
                spec,
                validation,
                rows,
                fit_model=model_summary(calibration, model),
                fit_experiment_ids=list(TRAIN_IDS),
                fitted_bout_threshold_ppm_per_s=threshold,
                post_outcome_matrix_diagnostic=True,
            ))
    cross_rows = [
        _aggregate(spec.identity, spec, train, cross_cases[spec.identity]) for spec in specs
    ]
    return cross_rows, validation_rows


def _control_matrix(
    train: tuple[OrebroExperiment, ...],
    validation: tuple[OrebroExperiment, ...],
    all_experiments: tuple[OrebroExperiment, ...],
    blocks: Mapping[tuple[int, int], tuple[OrebroSignalBlock, ...]],
    values: Mapping[tuple[int, str, int, float | None], np.ndarray],
    config: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cross_rows, validation_rows = [], []
    for spec in control_specs():
        folds = []
        for held in train:
            inner = tuple(item for item in train if item is not held)
            block_map, value_map, threshold = _maps_for_spec(
                spec, all_experiments, inner, blocks, values, config
            )
            subset = (
                exact_source_balanced_static_subset(
                    inner, block_map, value_map, k=spec.reporter_budget
                )
                if spec.arm == "exact_train_static_argmax_current" else None
            )
            identifier = held.condition.experiment_id
            folds.append(_case(
                held,
                block_map[identifier],
                control_predictions(value_map[identifier], spec, static_subset=subset),
                spec,
                fitted_static_subset=None if subset is None else list(subset),
                fit_experiment_ids=[item.condition.experiment_id for item in inner],
                fitted_bout_threshold_ppm_per_s=threshold,
            ))
        cross_rows.append(_aggregate(spec.identity, spec, train, folds))
        block_map, value_map, threshold = _maps_for_spec(
            spec, all_experiments, train, blocks, values, config
        )
        subset = (
            exact_source_balanced_static_subset(
                train, block_map, value_map, k=spec.reporter_budget
            )
            if spec.arm == "exact_train_static_argmax_current" else None
        )
        cases = []
        for experiment in validation:
            identifier = experiment.condition.experiment_id
            cases.append(_case(
                experiment,
                block_map[identifier],
                control_predictions(value_map[identifier], spec, static_subset=subset),
                spec,
                fitted_static_subset=None if subset is None else list(subset),
            ))
        validation_rows.append(_aggregate(
            spec.identity,
            spec,
            validation,
            cases,
            fitted_static_subset=None if subset is None else list(subset),
            fit_experiment_ids=list(TRAIN_IDS),
            fitted_bout_threshold_ppm_per_s=threshold,
            post_outcome_matrix_diagnostic=True,
        ))
    return cross_rows, validation_rows


def _full_map_diagnostics(
    experiments: Iterable[OrebroExperiment],
    train: tuple[OrebroExperiment, ...],
    blocks: Mapping[tuple[int, int], tuple[OrebroSignalBlock, ...]],
    values: Mapping[tuple[int, str, int, float | None], np.ndarray],
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    for experiment in experiments:
        identifier = experiment.condition.experiment_id
        for feature in FEATURES:
            for window in WINDOWS:
                local_blocks = blocks[(identifier, window)]
                threshold = (
                    _select_bout_threshold(train, window, blocks, values, config)
                    if feature == "bout_frequency" else None
                )
                matrix = values[(identifier, feature, window, threshold)]
                predictions = np.argmax(matrix, axis=1).astype(np.int64)
                release = _release_indices(local_blocks)
                target = experiment.source_cell_node
                percentile = np.mean([
                    np.mean(row <= row[target]) for row in matrix[release]
                ])
                rows.append({
                    "partition": experiment.condition.partition,
                    "feature": feature,
                    "window_seconds": window,
                    "fitted_bout_threshold_ppm_per_s": threshold,
                    **prediction_metrics(experiment, local_blocks, predictions),
                    "mean_target_response_percentile": float(percentile),
                    "diagnostic_only_current_all_27_nodes": True,
                })
    return rows


def run_orebro_spatial_likelihood_root_cause(
    data: Orebro3DSENData, config: Mapping[str, Any],
) -> dict[str, Any]:
    validate_orebro_spatial_likelihood_config(config)
    by_id = {item.condition.experiment_id: item for item in data.experiments}
    if (
        tuple(data.opened_partitions) != ("train", "validation")
        or set(by_id) != set(TRAIN_IDS + VALIDATION_IDS)
        or not set(TEST_IDS).issubset(data.unopened_experiment_ids)
    ):
        raise ValueError("Örebro root-cause matrix opened the wrong experiment partitions")
    train = tuple(by_id[identifier] for identifier in TRAIN_IDS)
    validation = tuple(by_id[identifier] for identifier in VALIDATION_IDS)
    all_experiments = train + validation
    blocks, values = _build_assets(all_experiments, config)
    candidate_cross_fit, validation_candidates = _candidate_matrix(
        train, validation, all_experiments, blocks, values, config
    )
    control_cross_fit, validation_controls = _control_matrix(
        train, validation, all_experiments, blocks, values, config
    )
    evaluation = evaluate_orebro_spatial_likelihood(
        candidate_cross_fit,
        control_cross_fit,
        validation_candidates,
        validation_controls,
        config["gate"],
    )
    for row in validation_candidates:
        row["validation_role"] = (
            "cross_fit_preselected_gate_candidate"
            if row["identity"] == evaluation["selected_candidate_identity"]
            else "post_outcome_root_cause_diagnostic_only"
        )
    for row in validation_controls:
        row["validation_role"] = (
            "cross_fit_preselected_whole_gate_reference"
            if row["identity"] == evaluation["selected_reference_identity"]
            else "post_outcome_root_cause_diagnostic_only"
        )
    return {
        "schema": config["schema"],
        "test_experiments_opened": False,
        "candidate_cross_fit_matrix": candidate_cross_fit,
        "control_cross_fit_matrix": control_cross_fit,
        "consumed_validation_candidate_matrix": validation_candidates,
        "consumed_validation_control_matrix": validation_controls,
        "full_map_response_diagnostics": _full_map_diagnostics(
            all_experiments, train, blocks, values, config
        ),
        **evaluation,
        "split_diagnostics": {
            "train_source_cell_counts": {
                "C101": 5,
                "C210": 1,
            },
            "consumed_validation_source_cells": [
                list(item.condition.source_cell) for item in validation
            ],
            "validation_cells_unseen_in_train": [
                list(item.condition.source_cell) for item in validation
            ],
            "source_cell_balanced_cross_fit_selection": True,
            "consumed_validation_is_development_only": True,
            "unopened_test_experiment_ids": list(TEST_IDS),
        },
        "source_manifest": data.source_manifest,
    }


__all__ = ["run_orebro_spatial_likelihood_root_cause"]
