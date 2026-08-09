"""Frozen contract lifecycle for the MetroPT temporal-reporter gate."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Mapping

import yaml

from autorole.data.types import load_sensor_graph
from autorole.hardware.capacity_estimates import canonical_sha256
from autorole.train.checkpoints import processed_fingerprint
from autorole.train.temporal_reporter_gate import (
    FAIL_ACTION,
    PASS_ACTION,
    TemporalReporterGateConfig,
    describe_temporal_reporter_gate,
    run_temporal_reporter_gate,
)
from autorole.utils.provenance import file_evidence


SCHEMA = "autorole.metropt-temporal-reporter-gate"
def _resolve_config(contract: Mapping) -> TemporalReporterGateConfig:
    if contract.get("schema") != SCHEMA or contract.get("version") != 1:
        raise ValueError("unsupported temporal reporter contract schema")
    if contract.get("exploratory") is not True or contract.get("paper_eligible") is not False:
        raise ValueError("temporal reporter contract must remain exploratory")
    source = contract.get("source")
    task = contract.get("task")
    model = contract.get("model")
    validation = contract.get("validation")
    gate = contract.get("gate")
    outputs = contract.get("outputs")
    if not all(isinstance(row, Mapping) for row in (source, task, model, validation, gate, outputs)):
        raise ValueError("temporal reporter contract has incomplete sections")
    fixed = {
        "source": {
            "processed": "data/processed/official/metropt3_apu",
            "fingerprint": "c71e5d48238c70cdd76ad87db41ba00a705f7b03fd5ec36f5619abfe7274439e",
            "expected_shape": [1516948, 1, 15],
            "split_protocol": "february_train_march_april_validation_may_onward_test",
            "normalization": "train_only_standard_zscore",
            "label_name": "event",
            "label_provenance": "uci_dataset_791_published_company_failure_report_intervals",
            "test_policy": "never_index_test_for_design_fit_ranking_selection_or_gate",
        },
        "task": {
            "contract": "independent_one_step_current_value_masking_not_burst_recovery",
            "physical_sources": 1,
            "local_lag": 1,
            "reporter_lags": [2, 3, 4, 5, 6, 7, 8],
            "reporter_count_k": 2,
            "gain": 1.0,
            "noise_std": 0.0,
            "graph_used_in_scoring": False,
            "topology_claim": "causal_lag_views_not_physical_sensor_nodes_or_graph",
        },
        "model": {
            "family": "shared_masked_multivariate_ridge",
            "subset_conditioned_heads": False,
            "uniform_train_subset_weighting": "all_21_k2_subsets_equal",
            "intercept_regularized": False,
            "ridge": 0.001,
            "fit_segment_count": 27,
            "fit_windows": 64,
            "rank_segments": "remaining_9_train_segments",
            "rank_windows": 32,
            "selection_window_steps": 32,
        },
        "validation": {
            "phases": ["normal", "onset", "interior", "recovery"],
            "windows_per_phase": 16,
            "reset_safe_interval": "[start-8,start+32) in one validation segment",
            "static": "lowest_macro_rmse_k2_subset_on_disjoint_train_rank_windows",
            "oracle": "target_aware_lowest_macro_rmse_k2_subset_once_per_validation_window",
            "uses_validation_target": True,
            "deployable": False,
            "switch_cost_charged": False,
        },
        "gate": {
            "min_static_relative_macro_rmse_gain_over_local": 0.05,
            "min_oracle_relative_macro_rmse_gain_over_static": 0.10,
            "min_oracle_phase_relative_macro_rmse_gain": 0.05,
            "min_oracle_phase_wins": 3,
            "min_within_phase_subset_change_fraction": 0.20,
            "min_oracle_distinct_subsets": 3,
            "on_pass": PASS_ACTION,
            "on_failure": FAIL_ACTION,
        },
    }
    sections = {
        "source": source,
        "task": task,
        "model": model,
        "validation": validation,
        "gate": gate,
    }
    for section, fields in fixed.items():
        for key, expected in fields.items():
            if sections[section].get(key) != expected:
                raise ValueError(f"temporal reporter contract drifted at {section}.{key}")
    config = TemporalReporterGateConfig(
        label_name=str(source["label_name"]),
        expected_label_provenance=str(source["label_provenance"]),
        local_lag=int(task["local_lag"]),
        reporter_lags=tuple(int(value) for value in task["reporter_lags"]),
        reporter_count=int(task["reporter_count_k"]),
        fit_segment_count=int(model["fit_segment_count"]),
        fit_windows=int(model["fit_windows"]),
        rank_windows=int(model["rank_windows"]),
        validation_windows_per_phase=int(validation["windows_per_phase"]),
        selection_window_steps=int(model["selection_window_steps"]),
        ridge=float(model["ridge"]),
        static_relative_gain_min=float(gate["min_static_relative_macro_rmse_gain_over_local"]),
        oracle_relative_gain_min=float(gate["min_oracle_relative_macro_rmse_gain_over_static"]),
        oracle_phase_relative_gain_min=float(gate["min_oracle_phase_relative_macro_rmse_gain"]),
        oracle_phase_wins_min=int(gate["min_oracle_phase_wins"]),
        schedule_change_fraction_min=float(gate["min_within_phase_subset_change_fraction"]),
        oracle_distinct_subsets_min=int(gate["min_oracle_distinct_subsets"]),
    )
    expected_shape = source["expected_shape"]
    if not isinstance(expected_shape, list) or len(expected_shape) != 3:
        raise ValueError("temporal reporter expected shape is invalid")
    config.validate(int(expected_shape[2]))
    return config


def load_temporal_reporter_contract(path: str | Path) -> tuple[dict, dict]:
    source = Path(path).resolve()
    contract = yaml.safe_load(source.read_bytes()) or {}
    if not isinstance(contract, Mapping):
        raise ValueError("temporal reporter contract must be a mapping")
    config = _resolve_config(contract)
    evidence = {
        **file_evidence(source, purpose="frozen_metropt_temporal_reporter_contract"),
        "contract_sha256": canonical_sha256(contract),
        "resolved_config": config,
    }
    return dict(contract), evidence


def temporal_reporter_plan(contract: Mapping, provenance: Mapping) -> dict:
    contract_path = Path(str(provenance["path"]))
    current_contract = yaml.safe_load(contract_path.read_bytes()) or {}
    current_evidence = file_evidence(
        contract_path, purpose="frozen_metropt_temporal_reporter_contract"
    )
    if (
        current_contract != contract
        or current_evidence["sha256"] != provenance.get("sha256")
        or canonical_sha256(contract) != provenance.get("contract_sha256")
    ):
        raise ValueError("temporal reporter contract changed after validation")
    config = _resolve_config(contract)
    if provenance.get("resolved_config") != config:
        raise ValueError("temporal reporter resolved config changed after validation")
    source = contract["source"]
    processed = Path(str(source["processed"]))
    fingerprint = processed_fingerprint(processed)
    if fingerprint != source.get("fingerprint"):
        raise ValueError("temporal reporter source fingerprint changed")
    data = load_sensor_graph(processed, normalize=True)
    if list(data.x.shape) != list(source["expected_shape"]):
        raise ValueError("temporal reporter source shape changed")
    if data.metadata.get("split_protocol") != source.get("split_protocol"):
        raise ValueError("temporal reporter split protocol changed")
    if data.normalization is None or data.normalization.contract.get("fit_split") != "train_only":
        raise ValueError("temporal reporter gate requires train-only normalization")
    description = describe_temporal_reporter_gate(data, config)
    report = Path(str(contract["outputs"]["report"]))
    allowed = (Path.cwd() / "runs" / "metropt_dynamicity" / "_exploratory").resolve()
    if report.is_absolute() or report.parts[:3] != (
        "runs",
        "metropt_dynamicity",
        "_exploratory",
    ):
        raise ValueError("temporal reporter output must remain exploratory")
    resolved_report = (Path.cwd() / report).resolve()
    if not resolved_report.is_relative_to(allowed):
        raise ValueError("temporal reporter output escapes its exploratory directory")
    return {
        "schema": "autorole.metropt-temporal-reporter-plan.v1",
        "contract": {
            **current_evidence,
            "contract_sha256": canonical_sha256(contract),
        },
        "source": {
            "processed": str(processed),
            "fingerprint": fingerprint,
            "shape": list(data.x.shape),
        },
        "config": asdict(config),
        "description": description,
        "output": str(report),
        "held_out_test_consulted": False,
    }


def execute_temporal_reporter_gate(contract: Mapping, provenance: Mapping) -> dict:
    plan = temporal_reporter_plan(contract, provenance)
    output = Path(plan["output"])
    if output.exists():
        raise ValueError("temporal reporter gate refuses to overwrite an existing report")
    data = load_sensor_graph(plan["source"]["processed"], normalize=True)
    result = {**plan, **run_temporal_reporter_gate(data, _resolve_config(contract))}
    result["result_sha256"] = canonical_sha256(result)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output)
    return result


__all__ = [
    "execute_temporal_reporter_gate",
    "load_temporal_reporter_contract",
    "temporal_reporter_plan",
]
