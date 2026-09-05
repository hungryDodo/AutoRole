"""Frozen Beijing PM2.5 packet-loss root-cause experiment."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import yaml

from autorole.data.beijing_pm25 import BeijingPM25Trace
from autorole.data.beijing_pm25_access import fit_shared_trigger
from autorole.data.beijing_pm25_loss import (
    LossSpec,
    freeze_event_actions,
    freeze_periodic_actions,
    run_lossy_arm,
)
from autorole.data.beijing_pm25_state_space import fit_model, normalized


DEFAULT_CONFIG = Path("configs/tasks/beijing_pm25_loss_sensitivity.yaml")
EXPECTED_SEEDS = tuple(range(2026090501, 2026090509))
EXPECTED_DECODERS = ("naive_silence", "received_only", "loss_label_oracle")
NUMERIC_WORK = (
    "sensor_tx_bytes", "sink_rx_bytes", "sink_ack_tx_bytes", "sensor_ack_rx_bytes",
    "total_tx_bytes", "total_rx_bytes", "sink_listen_slots", "sensor_ack_listen_slots",
    "total_listener_slot_node_units", "failed_frames", "retry_attempts",
    "maximum_node_tx_attempts", "measurement_frames_requested", "status_frames_requested",
    "reports_received",
)


def load_loss_sensitivity_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    parent, source, loss = value.get("parent", {}), value.get("source", {}), value.get("loss", {})
    matrix, decision, limits = (
        value.get("matrix", {}), value.get("decision", {}), value.get("limits", {}),
    )
    if (
        value.get("schema") != "autorole.beijing_pm25_loss_sensitivity"
        or value.get("schema_version") != 1
        or parent.get("sha256") != "1a55a817ad741fe1a5d2afa51c5d9445ac15d07d38e639777b038cda0329d07b"
        or parent.get("decision") != "BEIJING_PRICED_ACCESS_REQUIRES_REWORK"
        or parent.get("selected_candidate") != "shared_r25_status_slots"
        or parent.get("selected_reference") != "covariance_available_k3_probe_grant"
        or source.get("reserved_evaluation_opened") is not False
        or float(loss.get("attempt_success_probability", -1)) != 0.9
        or tuple(loss.get("max_retries", ())) != (0, 1)
        or tuple(loss.get("transport_seeds", ())) != EXPECTED_SEEDS
        or loss.get("outcome_namespace") != "beijing_pm25_loss_v1_mechanism_select"
        or tuple(matrix.get("event_decoders", ())) != EXPECTED_DECODERS
        or matrix.get("expected_rows") != 64
        or matrix.get("same_event_action_and_transport_tape_across_decoders") is not True
        or float(decision.get("minimum_oracle_gain_over_periodic", -1)) != 0.15
        or float(decision.get("minimum_oracle_advantage_over_naive_without_retry", -1)) != 0.10
        or float(decision.get("minimum_retry_retention_of_oracle_gain", -1)) != 0.80
        or limits.get("mechanism_select_only") is not True
        or limits.get("consumed_audit_opened_by_this_run") is not False
        or limits.get("reserved_evaluation_opened") is not False
    ):
        raise ValueError("Beijing loss-sensitivity boundary changed")
    if any(int(loss[key]) < 0 for key in (
        "frame_overhead_bytes", "measurement_payload_bytes", "status_payload_bytes",
        "ack_frame_bytes",
    )):
        raise ValueError("Beijing loss-sensitivity byte accounting changed")
    return value


def _ranges(config: Mapping[str, object]) -> dict[str, tuple[datetime, datetime]]:
    source = config["source"]
    return {
        key: tuple(datetime.fromisoformat(str(item)) for item in source[key])  # type: ignore[index]
        for key in ("model_fit", "mechanism_fit", "mechanism_select")
    }  # type: ignore[return-value]


def _gain(candidate: float, reference: float) -> float:
    if not math.isfinite(candidate) or not math.isfinite(reference) or reference <= 0:
        raise ValueError("loss-sensitivity gain inputs are invalid")
    return 1.0 - candidate / reference


def _bootstrap_gain(
    candidate: Sequence[float], reference: Sequence[float], seed: int,
) -> list[float]:
    left, right = np.asarray(candidate, dtype=float), np.asarray(reference, dtype=float)
    if left.shape != right.shape or left.ndim != 1 or len(left) < 8:
        raise ValueError("paired loss-sensitivity bootstrap roster is invalid")
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(left), size=(4000, len(left)))
    values = 1.0 - left[picks].mean(axis=1) / right[picks].mean(axis=1)
    return [float(item) for item in np.quantile(values, (0.025, 0.975))]


def _mean_rows(rows: Sequence[Mapping[str, object]]) -> dict[str, float]:
    fields = ("full_field_mse", "unreported_cell_mse", *NUMERIC_WORK)
    return {field: float(np.mean([float(row[field]) for row in rows])) for field in fields}


def _paired_comparison(
    candidate_rows: Sequence[Mapping[str, object]],
    reference_rows: Sequence[Mapping[str, object]],
    candidate_days: Sequence[Sequence[float]],
    reference_days: Sequence[Sequence[float]],
    *,
    bootstrap_seed: int,
) -> dict[str, object]:
    candidate_mse = [float(row["full_field_mse"]) for row in candidate_rows]
    reference_mse = [float(row["full_field_mse"]) for row in reference_rows]
    candidate_by_day = np.asarray(candidate_days, dtype=float).mean(axis=0)
    reference_by_day = np.asarray(reference_days, dtype=float).mean(axis=0)
    return {
        "mean_full_field_mse_gain": _gain(float(np.mean(candidate_mse)), float(np.mean(reference_mse))),
        "positive_transport_seeds": int(sum(a < b for a, b in zip(candidate_mse, reference_mse))),
        "transport_seed_count": len(candidate_mse),
        "paired_seed_bootstrap_95": _bootstrap_gain(candidate_mse, reference_mse, bootstrap_seed),
        "positive_days": int(np.sum(candidate_by_day < reference_by_day)),
        "day_count": len(candidate_by_day),
        "paired_daily_bootstrap_95": _bootstrap_gain(
            candidate_by_day, reference_by_day, bootstrap_seed + 100,
        ),
    }


def run_loss_sensitivity(
    design_trace: BeijingPM25Trace,
    config: Mapping[str, object],
    parent: Mapping[str, object],
) -> dict[str, object]:
    """Run the frozen 64-row mechanism-select matrix."""

    if parent.get("decision") != config["parent"]["decision"]:  # type: ignore[index]
        raise ValueError("Beijing loss-sensitivity parent decision changed")
    ranges, task = _ranges(config), config["task"]
    model = fit_model(design_trace, ranges["model_fit"][1], config)
    trace = normalized(design_trace, model, float(task["pm25_quantum_ug_m3"]))  # type: ignore[index]
    trigger = fit_shared_trigger(
        trace, *ranges["model_fit"], *ranges["mechanism_fit"],
        ridge=float(config["model"]["ridge"]),  # type: ignore[index]
    )
    event = freeze_event_actions(
        trace, trigger, *ranges["mechanism_select"], rate=float(task["trigger_rate"]),  # type: ignore[index]
    )
    periodic = freeze_periodic_actions(trace, *ranges["mechanism_select"])
    loss, rows, daily = config["loss"], [], {}  # type: ignore[assignment]
    for retries in loss["max_retries"]:  # type: ignore[index]
        spec = LossSpec(
            float(loss["attempt_success_probability"]), int(retries),  # type: ignore[index]
            int(loss["frame_overhead_bytes"]), int(loss["measurement_payload_bytes"]),  # type: ignore[index]
            int(loss["status_payload_bytes"]), int(loss["ack_frame_bytes"]),  # type: ignore[index]
        )
        for seed in loss["transport_seeds"]:  # type: ignore[index]
            periodic_row, periodic_days = run_lossy_arm(
                trace, model, trigger, periodic, "received_only", spec,
                transport_seed=int(seed), outcome_namespace=str(loss["outcome_namespace"]),  # type: ignore[index]
            )
            periodic_row.update({"arm": "periodic_k3_received_only", "transport_seed": int(seed)})
            rows.append(periodic_row)
            daily[(int(retries), int(seed), "periodic_k3_received_only")] = periodic_days
            event_rows = []
            for decoder in EXPECTED_DECODERS:
                row, days = run_lossy_arm(
                    trace, model, trigger, event, decoder, spec,
                    transport_seed=int(seed), outcome_namespace=str(loss["outcome_namespace"]),  # type: ignore[index]
                )
                row.update({"arm": f"shared_r25_{decoder}", "transport_seed": int(seed)})
                rows.append(row)
                daily[(int(retries), int(seed), f"shared_r25_{decoder}")] = days
                event_rows.append(row)
            paired_fields = ("action_sha256", "transport_sha256", *NUMERIC_WORK)
            if any(len({str(row[field]) for row in event_rows}) != 1 for field in paired_fields):
                raise AssertionError("event decoder changed its action or transport tape")
    if len(rows) != int(config["matrix"]["expected_rows"]):  # type: ignore[index]
        raise AssertionError("loss-sensitivity matrix row count changed")
    reliable = LossSpec(1.0, 0)
    reliable_event, _ = run_lossy_arm(
        trace, model, trigger, event, "loss_label_oracle", reliable,
        transport_seed=0, outcome_namespace=str(loss["outcome_namespace"]),  # type: ignore[index]
    )
    reliable_periodic, _ = run_lossy_arm(
        trace, model, trigger, periodic, "received_only", reliable,
        transport_seed=0, outcome_namespace=str(loss["outcome_namespace"]),  # type: ignore[index]
    )
    parent_candidate = parent["selection"]["validation_candidate"]  # type: ignore[index]
    if not math.isclose(
        float(reliable_event["full_field_mse"]), float(parent_candidate["full_field_mse"]),
        rel_tol=0.0, abs_tol=1e-14,
    ):
        raise AssertionError("reliable replay does not reproduce the retained parent")

    def group(retries: int, arm: str) -> tuple[list[dict], list[list[float]]]:
        selected = [
            row for row in rows
            if row["max_retries"] == retries and row["arm"] == arm
        ]
        days = [daily[(retries, int(row["transport_seed"]), arm)] for row in selected]
        return selected, days

    aggregates: dict[str, dict[str, float]] = {}
    for retries in (0, 1):
        for arm in ("periodic_k3_received_only", *(f"shared_r25_{d}" for d in EXPECTED_DECODERS)):
            arm_rows, _ = group(retries, arm)
            aggregates[f"retry{retries}/{arm}"] = _mean_rows(arm_rows)
    comparisons = {}
    comparison_id = 0
    for retries in (0, 1):
        reference_rows, reference_days = group(retries, "periodic_k3_received_only")
        for decoder in EXPECTED_DECODERS:
            candidate_rows, candidate_days = group(retries, f"shared_r25_{decoder}")
            comparisons[f"retry{retries}/{decoder}_vs_periodic"] = _paired_comparison(
                candidate_rows, reference_rows, candidate_days, reference_days,
                bootstrap_seed=2026090510 + comparison_id,
            )
            comparison_id += 1
    zero_oracle = aggregates["retry0/shared_r25_loss_label_oracle"]
    zero_naive = aggregates["retry0/shared_r25_naive_silence"]
    one_oracle = aggregates["retry1/shared_r25_loss_label_oracle"]
    one_naive = aggregates["retry1/shared_r25_naive_silence"]
    reliable_gain = _gain(
        float(reliable_event["full_field_mse"]), float(reliable_periodic["full_field_mse"]),
    )
    oracle_gain = _gain(zero_oracle["full_field_mse"], aggregates["retry0/periodic_k3_received_only"]["full_field_mse"])
    retry_gain = _gain(one_naive["full_field_mse"], aggregates["retry1/periodic_k3_received_only"]["full_field_mse"])
    oracle_advantage = _gain(zero_oracle["full_field_mse"], zero_naive["full_field_mse"])
    gap_without = zero_naive["full_field_mse"] - zero_oracle["full_field_mse"]
    gap_retry = one_naive["full_field_mse"] - one_oracle["full_field_mse"]
    incumbent = parent["selection"]["validation_reference"]  # type: ignore[index]
    conservative = {
        "full_field_mse_gain": _gain(one_naive["full_field_mse"], float(incumbent["full_field_mse"])),
        "tx_ratio": one_naive["total_tx_bytes"] / float(incumbent["tx_frame_bytes"]),
        "rx_ratio": one_naive["total_rx_bytes"] / float(incumbent["rx_frame_bytes"]),
        "listener_ratio": one_naive["total_listener_slot_node_units"]
        / float(incumbent["total_listener_slot_node_units"]),
        "maximum_node_tx_ratio": one_naive["maximum_node_tx_attempts"]
        / float(incumbent["maximum_node_tx_frames"]),
        "boundary": "candidate_p0.9_retry1_vs_reliable_selected_incumbent_not_a_matched_radio_comparison",
    }
    decision_cfg = config["decision"]
    oracle_cmp = comparisons["retry0/loss_label_oracle_vs_periodic"]
    retry_cmp = comparisons["retry1/naive_silence_vs_periodic"]
    checks = {
        "oracle_gain": oracle_gain >= float(decision_cfg["minimum_oracle_gain_over_periodic"]),  # type: ignore[index]
        "oracle_advantage_without_retry": oracle_advantage
        >= float(decision_cfg["minimum_oracle_advantage_over_naive_without_retry"]),  # type: ignore[index]
        "retry_naive_gain": retry_gain
        >= float(decision_cfg["minimum_retry_naive_gain_over_periodic"]),  # type: ignore[index]
        "retry_retains_oracle_gain": retry_gain / oracle_gain
        >= float(decision_cfg["minimum_retry_retention_of_oracle_gain"]),  # type: ignore[index]
        "oracle_seed_robust": oracle_cmp["positive_transport_seeds"]
        >= int(decision_cfg["minimum_positive_transport_seeds"]),  # type: ignore[index]
        "retry_seed_robust": retry_cmp["positive_transport_seeds"]
        >= int(decision_cfg["minimum_positive_transport_seeds"]),  # type: ignore[index]
        "oracle_intervals_positive": oracle_cmp["paired_seed_bootstrap_95"][0] > 0
        and oracle_cmp["paired_daily_bootstrap_95"][0] > 0,
        "retry_intervals_positive": retry_cmp["paired_seed_bootstrap_95"][0] > 0
        and retry_cmp["paired_daily_bootstrap_95"][0] > 0,
        "conservative_incumbent_task": conservative["full_field_mse_gain"]
        >= float(decision_cfg["conservative_incumbent_requires_full_mse_gain"]),  # type: ignore[index]
        "conservative_incumbent_work": all(
            conservative[key] <= 1.0 for key in (
                "tx_ratio", "rx_ratio", "listener_ratio", "maximum_node_tx_ratio",
            )
        ),
    }
    return {
        "schema": "autorole.beijing_pm25_loss_sensitivity.result.v1",
        "matrix_rows": rows,
        "aggregates": aggregates,
        "comparisons": comparisons,
        "mechanism": {
            "reliable_event_mse": reliable_event["full_field_mse"],
            "reliable_periodic_mse": reliable_periodic["full_field_mse"],
            "reliable_event_gain": reliable_gain,
            "no_retry_oracle_gain": oracle_gain,
            "no_retry_oracle_gain_retention": oracle_gain / reliable_gain,
            "no_retry_oracle_advantage_over_naive": oracle_advantage,
            "one_retry_naive_gain": retry_gain,
            "one_retry_naive_retention_of_oracle_gain": retry_gain / oracle_gain,
            "one_retry_fraction_of_oracle_gap_closed": 1.0 - gap_retry / gap_without,
            "event_action_sha256": event.action_sha256,
            "periodic_action_sha256": periodic.action_sha256,
        },
        "conservative_incumbent_comparison": conservative,
        "checks": checks,
        "decision": (
            "CONTINUE_ONE_RETRY_AGGREGATE_LOSS_SENSITIVITY"
            if all(checks.values()) else "STOP_OR_REWORK_BEIJING_LOSS_SEMANTICS"
        ),
        "boundaries": {
            "mechanism_select_only": True,
            "consumed_audit_opened_by_this_run": False,
            "reserved_evaluation_opened": False,
            "loss_label_oracle_admission_eligible": False,
            "native_radio_evidence": False,
        },
    }


__all__ = ["load_loss_sensitivity_config", "run_loss_sensitivity"]
