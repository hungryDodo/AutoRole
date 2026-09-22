"""Frozen, development-only EPA t+2 predictive-utility preflight."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import yaml

from autorole.data.epa_aqs_pm25_development import (
    DEFAULT_DATA_ROOT,
    EPAAQSFieldTrace,
    load_boundary,
    load_development_fields,
)
from autorole.data.epa_aqs_pm25_event_profile import (
    change_label,
    fit_change_calibration,
    load_event_profile_config,
    sha256_path,
)
from autorole.data.epa_aqs_pm25_tplus2_predictive_utility_metrics import (
    candidate_gate,
    metric_row,
    paired_month,
    select_candidate,
)
from autorole.data.epa_aqs_pm25_tplus2_predictive_utility_model import (
    BUDGETED,
    CANDIDATES,
    CEILINGS,
    CONTROLS,
    POLICIES,
    REFERENCES,
    _utility,
    fit_plan,
    mechanism_check,
    replay,
)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = (
    ROOT / "configs/tasks/epa_aqs_pm25_tplus2_predictive_utility_preflight.yaml"
)
PROFILE = ROOT / "outputs/p1r_epa_aqs/epa_aqs_pm25_pollution_event_profile_v1.json"
CAUSAL = (
    ROOT / "outputs/p1r_epa_aqs/epa_aqs_pm25_causal_acquisition_feasibility_v1.json"
)


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"predictive {name} must be a mapping")
    return value


def load_predictive_utility_config(
    path: str | Path = DEFAULT_CONFIG,
) -> dict[str, object]:
    config = _mapping(yaml.safe_load(Path(path).read_text()), "config")
    canonical = _mapping(yaml.safe_load(DEFAULT_CONFIG.read_text()), "canonical config")
    if config != canonical:
        raise ValueError("EPA predictive config differs from canonical")
    source = _mapping(config.get("source"), "source")
    task = _mapping(config.get("task"), "task")
    matrix = _mapping(config.get("matrix"), "matrix")
    boundaries = _mapping(config.get("boundaries"), "boundaries")
    if (
        config.get("schema")
        != "autorole.epa_aqs_pm25_tplus2_predictive_utility_preflight"
        or config.get("schema_version") != 1
        or source.get("held_values_opened") is not False
        or source.get("held_year") != 2024
        or source.get("held_deployment") != "detroit"
        or task.get("attempted_senses_per_budgeted_arm") != 35_040
        or tuple(matrix.get("candidates", ())) != CANDIDATES
        or tuple(matrix.get("matched_controls", ())) != CONTROLS
        or tuple(matrix.get("privileged_references", ())) != REFERENCES
        or tuple(matrix.get("ceilings", ())) != CEILINGS
        or matrix.get("expected_rows") != 80
        or matrix.get("expected_candidate_control_comparisons") != 96
        or boundaries.get("maximum_single_thread_wall_seconds") != 180
        or boundaries.get("maximum_peak_rss_bytes") != 2_147_483_648
        or boundaries.get("no_2024_or_Detroit_access") is not True
    ):
        raise ValueError("EPA predictive boundary changed")
    return dict(config)


def load_parent_results(
    config: Mapping[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    source = _mapping(config["source"], "source")
    if (
        sha256_path(PROFILE) != source["parent_profile_sha256"]
        or sha256_path(CAUSAL) != source["parent_causal_result_sha256"]
    ):
        raise ValueError("EPA predictive parent identity changed")
    profile = json.loads(PROFILE.read_text())
    causal = json.loads(CAUSAL.read_text())
    if (
        profile.get("selected_task_label") != "fit_ar95_spatial_change"
        or causal.get("schema")
        != "autorole.epa_aqs_pm25_causal_acquisition_feasibility_result"
    ):
        raise ValueError("EPA predictive parent decision changed")
    return profile, causal


def _sentinels(causal: Mapping[str, object], field: str) -> tuple[int, int]:
    calibrations = _mapping(causal["calibrations"], "calibrations")
    row = _mapping(calibrations[field], "calibration field")
    fit = _mapping(row["fit"], "calibration fit")
    values = tuple(int(value) for value in fit["sentinel_indices"])
    if len(values) != 2 or len(set(values)) != 2:
        raise ValueError("parent sentinel pair changed")
    return values  # type: ignore[return-value]


def _model_fingerprint(model: Mapping[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for key in ("mean", "scale", "weights", "intercept"):
        value = np.asarray(model[key])
        digest.update(key.encode())
        digest.update(value.dtype.str.encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _fit_report(plan: Mapping[str, object]) -> dict[str, object]:
    models: dict[str, object] = {}
    model_fingerprints: dict[str, str] = {}
    for name, raw in _mapping(plan["models"], "models").items():
        model = _mapping(raw, f"model {name}")
        fingerprint = _model_fingerprint(model)  # type: ignore[arg-type]
        model_fingerprints[name] = fingerprint
        weights = np.asarray(model["weights"])
        models[name] = {
            "fingerprint": fingerprint,
            "feature_mean": np.asarray(model["mean"]).tolist(),
            "feature_scale": np.asarray(model["scale"]).tolist(),
            "weights": weights.tolist(),
            "intercept": np.asarray(model["intercept"]).tolist(),
            "prediction_MACs_per_decision": int(weights.size),
        }
    identity = {
        "sentinels": [int(value) for value in plan["sentinels"]],
        "static_pair": [int(value) for value in plan["static_pair"]],
        "state_pairs": {
            str(key): [int(value) for value in pair]
            for key, pair in _mapping(plan["state_pairs"], "state pairs").items()
        },
        "alphas": dict(_mapping(plan["alphas"], "alphas")),
        "model_fingerprints": model_fingerprints,
    }
    plan_fingerprint = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        **identity,
        "plan_fingerprint": plan_fingerprint,
        "alpha_validation_AP": {
            key: [float(value) for value in values]
            for key, values in _mapping(
                plan["alpha_validation_ap"], "alpha validation AP"
            ).items()
        },
        "alpha_selection_train_rows": int(plan["alpha_selection_train_rows"]),
        "alpha_selection_validation_mask_hours": int(
            plan["alpha_selection_validation_mask_hours"]
        ),
        "refit_rows": int(plan["refit_rows"]),
        "models": models,
    }


def _regret_diagnostics(
    label,
    plan: Mapping[str, object],
    result: Mapping[str, object],
    reference: Mapping[str, object],
) -> dict[str, object]:
    if result["policy"] == CEILINGS[0]:
        return {
            "decision_target_regret_applicable": False,
            "decision_target_regret_reason": "all-node ceiling has no selected pair",
        }
    severity = np.where(label.node_valid, label.severity, 0.0)
    sentinels = tuple(int(value) for value in plan["sentinels"])
    result_pairs = result["pairs"]
    reference_pairs = reference["pairs"]
    regrets: list[float] = []
    for hour in result["decision_hours"]:
        target = int(hour) + 2
        selected_utility = float(
            _utility(severity[target, sentinels + tuple(result_pairs[target])])
        )
        reference_utility = float(
            _utility(severity[target, sentinels + tuple(reference_pairs[target])])
        )
        regret = reference_utility - selected_utility
        if regret < -1e-12:
            raise ValueError("future reference did not maximize t+2 pair utility")
        regrets.append(max(0.0, regret))
    if not regrets:
        raise ValueError("predictive replay produced no complete decisions")
    values = np.asarray(regrets, dtype=np.float64)
    return {
        "decision_target_regret_applicable": True,
        "decision_target_regret_units": "AR95_normalized_severity",
        "decision_target_regret_decisions": len(regrets),
        "decision_target_regret_mean": float(values.mean()),
        "decision_target_regret_median": float(np.median(values)),
        "decision_target_regret_p95": float(np.quantile(values, 0.95)),
        "decision_target_regret_max": float(values.max()),
    }


def _invalid_comparison(
    field: str, phase: int, candidate: str, control: str, error: Exception,
) -> dict[str, object]:
    return {
        "field": field,
        "phase": phase,
        "candidate": candidate,
        "control": control,
        "valid": False,
        "failure": f"{type(error).__name__}: {error}",
        "paired_month_mean_ap_difference_bootstrap_95": None,
    }


def evaluate_predictive_utility(
    traces: Mapping[tuple[str, int], EPAAQSFieldTrace],
    config: Mapping[str, object],
    profile: Mapping[str, object],
    causal: Mapping[str, object],
) -> dict[str, object]:
    """Evaluate only the four frozen development fields."""
    labels_config = _mapping(load_event_profile_config()["labels"], "labels")
    recipe = _mapping(labels_config["fit_ar95_spatial_change"], "recipe")
    boundary = load_boundary()
    offsets = {
        key: int(_mapping(value, key)["utc_offset_hours"])
        for key, value in _mapping(boundary["deployments"], "deployments").items()
    }
    source = _mapping(config["source"], "source")
    task = _mapping(config["task"], "task")
    matrix = _mapping(config["matrix"], "matrix")
    statistics = _mapping(config["statistics"], "statistics")
    specs = tuple(source["fields"])
    if any(
        int(_mapping(raw, "field")["evaluation_year"]) == 2024
        or str(_mapping(raw, "field")["evaluation_deployment"]) == "detroit"
        for raw in specs
    ):
        raise ValueError("predictive preflight attempted to cross the held boundary")

    calibration_cache: dict[tuple[str, int], tuple[object, object]] = {}
    plan_cache: dict[tuple[str, int], tuple[tuple[int, int], dict[str, object]]] = {}
    plans: dict[str, dict[str, object]] = {}
    fit_reports: dict[str, dict[str, object]] = {}
    labels: dict[str, object] = {}
    replays: dict[tuple[str, int, str], dict[str, object]] = {}
    mechanisms: dict[tuple[str, int, str], dict[str, object]] = {}
    rows: list[dict[str, object]] = []

    for raw in specs:
        spec = _mapping(raw, "field")
        field = str(spec["id"])
        fit_key = (str(spec["fit_deployment"]), int(spec["fit_year"]))
        evaluation_key = (
            str(spec["evaluation_deployment"]),
            int(spec["evaluation_year"]),
        )
        fit_trace = traces[fit_key]
        evaluation_trace = traces[evaluation_key]
        if fit_key not in calibration_cache:
            calibration = fit_change_calibration(
                fit_trace,
                ridge=float(recipe["ridge"]),
                quantile=float(recipe["absolute_residual_fit_quantile"]),
            )
            fit_label = change_label(
                fit_trace,
                calibration,
                minimum_nodes=int(recipe["minimum_changing_nodes"]),
            )
            calibration_cache[fit_key] = (calibration, fit_label)
        calibration, fit_label = calibration_cache[fit_key]
        label = change_label(
            evaluation_trace,
            calibration,
            minimum_nodes=int(recipe["minimum_changing_nodes"]),
        )
        sentinels = _sentinels(causal, field)
        if fit_key not in plan_cache:
            plan_cache[fit_key] = (
                sentinels,
                fit_plan(
                    fit_trace,
                    fit_label,
                    sentinels,
                    offsets[fit_trace.deployment],
                ),
            )
        cached_sentinels, plan = plan_cache[fit_key]
        if cached_sentinels != sentinels:
            raise ValueError("shared fit year has inconsistent parent sentinel identity")
        plans[field] = plan
        labels[field] = label
        report = _fit_report(plan)
        report["fit_deployment"] = fit_key[0]
        report["fit_year"] = fit_key[1]
        fit_reports[field] = report

        for phase in (0, 1):
            for policy in POLICIES:
                result = replay(
                    evaluation_trace,
                    label,
                    plan,
                    policy,
                    offsets[evaluation_trace.deployment],
                    phase,
                )
                if (
                    policy in BUDGETED
                    and int(result["work"]["attempted_senses"])
                    != int(task["attempted_senses_per_budgeted_arm"])
                ):
                    raise RuntimeError("predictive attempt invariant failed")
                replays[(field, phase, policy)] = result
            reference = replays[(field, phase, REFERENCES[0])]
            for policy in POLICIES:
                result = replays[(field, phase, policy)]
                work = dict(result["work"])
                work.update(_regret_diagnostics(label, plan, result, reference))
                result["work"] = work
                row = {
                    "field": field,
                    "phase": phase,
                    "policy": policy,
                    "action_sha256": result["action_sha256"],
                    "admission_eligible": result["admission_eligible"],
                    "uses_privileged_future_reference": result[
                        "uses_privileged_future_reference"
                    ],
                    **metric_row(
                        label,
                        result["score"],
                        work,
                        tuple(int(value) for value in statistics["episode_detection_hours"]),
                    ),
                }
                rows.append(row)
                replays[(field, phase, policy)] = {**result, **row}
            for candidate in CANDIDATES:
                mechanisms[(field, phase, candidate)] = mechanism_check(
                    evaluation_trace,
                    label,
                    plan,
                    candidate,
                    offsets[evaluation_trace.deployment],
                    phase,
                )

    fields = tuple(str(_mapping(raw, "field")["id"]) for raw in specs)
    comparisons: list[dict[str, object]] = []
    comparison_lookup: dict[tuple[str, int, str, str], dict[str, object]] = {}
    for field in fields:
        for phase in (0, 1):
            for candidate in CANDIDATES:
                for control in CONTROLS:
                    try:
                        comparison = paired_month(
                            field=field,
                            phase=phase,
                            candidate=replays[(field, phase, candidate)],
                            control=replays[(field, phase, control)],
                            label=labels[field],
                            base_seed=int(statistics["bootstrap_seed"]),
                            samples=int(statistics["paired_month_bootstrap_samples"]),
                            minimum_onsets=int(statistics["minimum_onsets_per_month"]),
                            minimum_months=int(statistics["minimum_comparable_months"]),
                        )
                        comparison["valid"] = True
                    except ValueError as error:
                        comparison = _invalid_comparison(
                            field, phase, candidate, control, error
                        )
                    comparisons.append(comparison)
                    comparison_lookup[(field, phase, candidate, control)] = comparison

    selected, rankings = select_candidate(CANDIDATES, replays, fields, CONTROLS)
    horizons = tuple(int(value) for value in statistics["episode_detection_hours"])
    gates = {
        candidate: candidate_gate(
            candidate=candidate,
            fields=fields,
            rows=replays,
            comparisons={
                (field, phase, control): comparison_lookup[
                    (field, phase, candidate, control)
                ]
                for field in fields
                for phase in (0, 1)
                for control in CONTROLS
            },
            mechanisms=mechanisms,
            controls=CONTROLS,
            horizons=horizons,
            expected_attempts=int(task["attempted_senses_per_budgeted_arm"]),
        )
        for candidate in CANDIDATES
    }
    passed = bool(gates[selected]["pass"])
    decision = (
        "EPA_AQS_PREDICTIVE_UTILITY_DEVELOPMENT_GATE_PASS__"
        "IMPLEMENT_CONSUMED_DEVELOPMENT_ONLY"
        if passed
        else "EPA_AQS_PREDICTIVE_UTILITY_DEVELOPMENT_GATE_FAIL__"
        "REJECT_WITHOUT_OPENING_HELD_BOUNDARY"
    )

    row_keys = {(row["field"], row["phase"], row["policy"]) for row in rows}
    comparison_keys = {
        (row["field"], row["phase"], row["candidate"], row["control"])
        for row in comparisons
    }
    philadelphia_reports = [
        report for field, report in fit_reports.items() if field.startswith("philadelphia_")
    ]
    philadelphia_reused = (
        len(philadelphia_reports) == 2
        and len({row["plan_fingerprint"] for row in philadelphia_reports}) == 1
    )
    checks = {
        "rows": len(rows),
        "expected_rows": int(matrix["expected_rows"]),
        "unique_rows": len(row_keys),
        "comparisons": len(comparisons),
        "expected_comparisons": int(
            matrix["expected_candidate_control_comparisons"]
        ),
        "unique_comparisons": len(comparison_keys),
        "budgeted_attempts_exact": all(
            int(row["work"]["attempted_senses"])
            == int(task["attempted_senses_per_budgeted_arm"])
            for row in rows
            if row["policy"] in BUDGETED
        ),
        "philadelphia_2021_fit_reused": philadelphia_reused,
        "future_reference_admission_ineligible": all(
            row["admission_eligible"] is False
            and row["uses_privileged_future_reference"] is True
            for row in rows
            if row["policy"] in REFERENCES
        ),
        "held_2024_values_opened": False,
        "held_Detroit_values_opened": False,
    }
    if (
        checks["rows"] != checks["expected_rows"]
        or checks["unique_rows"] != checks["expected_rows"]
        or checks["comparisons"] != checks["expected_comparisons"]
        or checks["unique_comparisons"] != checks["expected_comparisons"]
        or checks["budgeted_attempts_exact"] is not True
        or checks["philadelphia_2021_fit_reused"] is not True
        or checks["future_reference_admission_ineligible"] is not True
    ):
        raise RuntimeError("predictive result-shape or identity invariant failed")

    return {
        "schema": "autorole.epa_aqs_pm25_tplus2_predictive_utility_preflight_result",
        "schema_version": 1,
        "id": config["id"],
        "config_sha256": sha256_path(DEFAULT_CONFIG),
        "parent_profile_sha256": source["parent_profile_sha256"],
        "parent_profile_id": profile.get("id"),
        "parent_causal_result_sha256": source["parent_causal_result_sha256"],
        "rows": rows,
        "comparisons": comparisons,
        "fits": fit_reports,
        "mechanism_checks": {
            "__".join(map(str, key)): value for key, value in mechanisms.items()
        },
        "candidate_rankings": rankings,
        "candidate_gates": gates,
        "selected_candidate": selected,
        "checks": checks,
        "decision": decision,
        "boundaries": dict(_mapping(config["boundaries"], "boundaries")),
    }


def run_predictive_utility_preflight(
    config_path: str | Path = DEFAULT_CONFIG,
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> dict[str, object]:
    config = load_predictive_utility_config(config_path)
    profile, causal = load_parent_results(config)
    traces = load_development_fields(load_boundary(), root=data_root)
    return evaluate_predictive_utility(traces, config, profile, causal)


__all__ = [
    "CAUSAL",
    "DEFAULT_CONFIG",
    "PROFILE",
    "evaluate_predictive_utility",
    "load_parent_results",
    "load_predictive_utility_config",
    "run_predictive_utility_preflight",
]
