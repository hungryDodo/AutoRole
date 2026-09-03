"""Strict configuration parser for the BattLeDIM multimodal diagnostic."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from autorole.data.battledim_persistent_selector_detector_models import DETECTOR_ROSTER


SCHEMA = "autorole.battledim-multimodal-data-sufficiency-matrix.v1"
VIEW_ROSTER = (
    "pressure_only",
    "pressure_flow",
    "pressure_level",
    "pressure_flow_level",
    "pressure_demand",
    "pressure_demand_flow_level",
)
CHANGE_LAGS = (1, 12, 72, 288, 2016)


def _exact(value: dict[str, Any], key: str, expected: Any) -> None:
    if value.get(key) != expected:
        raise ValueError(f"BattLeDIM multimodal {key} changed")


def load_multimodal_config_text(text: str) -> dict[str, Any]:
    value = yaml.safe_load(text)
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("BattLeDIM multimodal schema is unsupported")
    _exact(
        value,
        "parent",
        {
            "config": "configs/tasks/battledim_persistent_selector_detector_matrix.yaml",
            "config_sha256": "15b05450b7638a3877943e8d32b798839f23dc3d52199edadd7517cb8ebec343",
            "result": "outputs/p1r_battledim/battledim_persistent_selector_detector_matrix_v1.json",
            "result_sha256": "4c6a806323365d82e0972f524878be353cade08f4df7922bd2cfc222a707d462",
            "evidence_id": "autorole-p1r-battledim-persistent-selector-detector-matrix-v1-20260903",
        },
    )
    _exact(
        value,
        "source",
        {
            "dataset_id": "battledim",
            "record": "10.5281/zenodo.4017659",
            "pressure_sha256": "7782d890a7195699be94ddc01cba392da7ca285908afff619065a9616e04dcae",
            "demand_sha256": "713d9f03ff94128f44c7d8036a032cc1d7eebcbbc94fda9def2bbc3efc047dd5",
            "flow_sha256": "7f7e8625c9d92b083ee079a54cffb9ef803876de1e35017c1da0455968daf3ff",
            "level_sha256": "a1fc5f0229448a620b6220f4d079b3162a255b3070acdce448608fbfc760903c",
            "leakage_sha256": "e1abd9d549a18880d8ae704dc90c06c8a3d5aecbd2541fa091548ef392084ba6",
            "network_sha256": "a7551b86745f4cc3433c78e60023077fa1386947d4d35372ffd3a0405622b436",
        },
    )
    _exact(
        value,
        "split",
        {
            "clean_feature_fit_stop_step": 2310,
            "detector_fit_start_step": 2017,
            "detector_fit_stop_step": 18333,
            "detector_fit_event_ids": ["p257", "p461", "p232", "p427"],
            "tune_start_step": 18333,
            "tune_stop_step": 51571,
            "tune_event_ids": ["p673", "p628", "p538", "p866"],
            "consumed_validation_start_step": 51571,
            "consumed_validation_stop_step": 105120,
            "consumed_validation_event_ids": ["p31", "p654", "p810", "p183", "p158", "p369"],
            "response_horizon_steps": 2016,
        },
    )
    _exact(
        value,
        "features",
        {
            "modality_views": list(VIEW_ROSTER),
            "causal_change_lags_steps": list(CHANGE_LAGS),
            "pressure_change": "pressure_t_minus_lag_minus_pressure_t",
            "auxiliary_change": "auxiliary_t_minus_auxiliary_t_minus_lag",
            "robust_center_scale_fit": "per_channel_median_and_1_4826_mad_on_known_clean_prefix",
            "minimum_scale": 1.0e-6,
            "covariance_shrinkage": 0.20,
            "statistic": "normalized_shrinkage_hotelling_t2",
            "location": "largest_absolute_pressure_whitened_contribution",
        },
    )
    _exact(
        value,
        "detectors",
        {
            "roster": list(DETECTOR_ROSTER),
            "normalization": "detector_fit_background_median_and_q95_minus_median",
            "state_reset": "independently_at_detector_fit_tune_and_validation_boundaries",
        },
    )
    _exact(
        value,
        "alarm_grid",
        {
            "threshold_background_quantiles": [0.99, 0.995, 0.9975, 0.999],
            "persistence_steps": [1, 3, 6],
            "rearm_below_steps": [72, 288],
            "detector_fit_nuisance_budgets_per_event": [1, 2, 4, 8],
        },
    )
    _exact(
        value,
        "selection",
        {
            "primary_nuisance_budget_per_event": 2,
            "operating_point": "detector_fit_only",
            "whole_cell_selection": "tune_only",
            "reference_pool": "pressure_only_all_lags_and_detectors",
            "candidate_pool": "all_auxiliary_views_all_lags_and_detectors",
            "order": "budget_met_then_minimum_tune_delay_then_misses_then_nuisance_then_localization_then_declared_order",
            "consumed_validation_cannot_change_selected_cells": True,
        },
    )
    _exact(
        value,
        "decision",
        {
            "minimum_mean_delay_gain": 0.15,
            "required_event_wins": 5,
            "require_no_more_false_alarms": True,
            "require_no_more_redundant_alarms": True,
            "require_no_more_false_negatives": True,
            "require_no_worse_censored_localization": True,
            "if_pass": "RETAIN_MULTIMODAL_STATE_ESTIMATION_FOR_PAID_SELECTOR_PILOT",
            "if_nontransfer_signal": "MULTIMODAL_SIGNAL_NONTRANSFER_REWORK_CAUSAL_SCALE_SELECTION",
            "otherwise": "PIVOT_REPORTER_FAULT_OPPORTUNITY",
        },
    )
    _exact(
        value,
        "research_basis",
        {
            "sicams": "https://doi.org/10.1016/j.eswa.2026.131450",
            "concurrent_leak_hybrid": "https://doi.org/10.1016/j.watres.2026.125538",
            "adaptive_graph_sampling": "https://arxiv.org/abs/1709.03726",
        },
    )
    _exact(
        value,
        "boundaries",
        {
            "official_2018_development_only": True,
            "evaluation_2019_opened": False,
            "auxiliary_telemetry_is_centralized_diagnostic_and_unaccounted": True,
            "every_modality_lag_detector_grid_row_retained": True,
            "no_post_validation_selection": True,
            "no_learner_simulator_firmware_radio_energy_ble_ppk2_or_hardware": True,
        },
    )
    _exact(
        value,
        "output_json",
        "outputs/p1r_battledim/battledim_multimodal_data_sufficiency_matrix_v1.json",
    )
    return value


def load_multimodal_config(path: str | Path) -> dict[str, Any]:
    return load_multimodal_config_text(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "CHANGE_LAGS",
    "SCHEMA",
    "VIEW_ROSTER",
    "load_multimodal_config",
    "load_multimodal_config_text",
]
