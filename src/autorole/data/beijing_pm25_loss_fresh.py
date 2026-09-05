"""One-shot fresh temporal evaluation of Beijing one-retry event reporting."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
from typing import Mapping

import numpy as np
import yaml

from autorole.data.beijing_pm25 import BeijingPM25Trace
from autorole.data.beijing_pm25_access import fit_shared_trigger, run_access_arm
from autorole.data.beijing_pm25_loss import (
    LossSpec,
    freeze_event_actions,
    freeze_periodic_actions,
    run_lossy_arm,
)
from autorole.data.beijing_pm25_loss_sensitivity import (
    EXPECTED_DECODERS,
    EXPECTED_SEEDS,
    NUMERIC_WORK,
    _gain,
    _mean_rows,
    _paired_comparison,
)
from autorole.data.beijing_pm25_state_space import fit_model, normalized


DEFAULT_CONFIG = Path("configs/tasks/beijing_pm25_loss_fresh.yaml")


def load_loss_fresh_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    parent, source, loss = value.get("selection_parent", {}), value.get("source", {}), value.get("loss", {})
    matrix, decision, limits = value.get("matrix", {}), value.get("decision", {}), value.get("limits", {})
    if (
        value.get("schema") != "autorole.beijing_pm25_loss_fresh"
        or value.get("schema_version") != 1
        or parent.get("sha256") != "2f57a8dc692679531783336b6ca5cf889204ed11ebd4c7fd0c27397d3d27d87d"
        or parent.get("decision") != "BEIJING_ONE_RETRY_CONSUMED_REPLICATION_SUPPORTED"
        or source.get("fresh_evaluation_opened_before_this_run") is not False
        or tuple(source.get("fresh_evaluation", ())) != (
            "2016-03-01T00:00:00", "2017-03-01T00:00:00",
        )
        or float(loss.get("attempt_success_probability", -1)) != 0.9
        or loss.get("max_retries") != 1
        or tuple(loss.get("transport_seeds", ())) != EXPECTED_SEEDS
        or loss.get("outcome_namespace") != "beijing_pm25_loss_v1_mechanism_select"
        or tuple(matrix.get("event_decoders", ())) != EXPECTED_DECODERS
        or matrix.get("selected_candidate") != "shared_r25_naive_silence"
        or tuple(matrix.get("reliable_controls", ())) != (
            "shared_r25_status_slots", "covariance_available_k3_probe_grant",
        )
        or matrix.get("expected_loss_rows") != 32
        or matrix.get("same_event_action_and_transport_tape_across_decoders") is not True
        or float(decision.get("minimum_candidate_gain_over_periodic", -1)) != 0.15
        or float(decision.get("minimum_candidate_gain_over_reliable_covariance_incumbent", -1)) != 0.15
        or float(decision.get("maximum_candidate_mse_degradation_from_reliable_event", -1)) != 0.05
        or float(decision.get("minimum_retention_of_oracle_gain", -1)) != 0.80
        or limits.get("one_shot_fresh_temporal_evaluation") is not True
        or limits.get("no_fit_selection_tuning_or_rerun_on_fresh_values") is not True
    ):
        raise ValueError("Beijing fresh loss-evaluation boundary changed")
    return value


def _ranges(config: Mapping[str, object]) -> dict[str, tuple[datetime, datetime]]:
    source = config["source"]
    return {
        key: tuple(datetime.fromisoformat(str(item)) for item in source[key])  # type: ignore[index]
        for key in ("model_fit", "mechanism_fit", "fresh_evaluation")
    }  # type: ignore[return-value]


def run_loss_fresh(
    design_trace: BeijingPM25Trace,
    fresh_trace: BeijingPM25Trace,
    config: Mapping[str, object],
    selection_parent: Mapping[str, object],
) -> dict[str, object]:
    if selection_parent.get("decision") != config["selection_parent"]["decision"]:  # type: ignore[index]
        raise ValueError("Beijing fresh evaluation parent changed")
    ranges, task, loss = _ranges(config), config["task"], config["loss"]
    model = fit_model(design_trace, ranges["model_fit"][1], config)
    design = normalized(design_trace, model, float(task["pm25_quantum_ug_m3"]))  # type: ignore[index]
    fresh = normalized(fresh_trace, model, float(task["pm25_quantum_ug_m3"]))  # type: ignore[index]
    trigger = fit_shared_trigger(
        design, *ranges["model_fit"], *ranges["mechanism_fit"],
        ridge=float(config["model"]["ridge"]),  # type: ignore[index]
    )
    event = freeze_event_actions(
        fresh, trigger, *ranges["fresh_evaluation"], rate=float(task["trigger_rate"]),  # type: ignore[index]
    )
    periodic = freeze_periodic_actions(fresh, *ranges["fresh_evaluation"])
    spec = LossSpec(
        float(loss["attempt_success_probability"]), int(loss["max_retries"]),  # type: ignore[index]
        int(loss["frame_overhead_bytes"]), int(loss["measurement_payload_bytes"]),  # type: ignore[index]
        int(loss["status_payload_bytes"]), int(loss["ack_frame_bytes"]),  # type: ignore[index]
    )
    rows, daily = [], {}
    for seed in loss["transport_seeds"]:  # type: ignore[index]
        periodic_row, periodic_days = run_lossy_arm(
            fresh, model, trigger, periodic, "received_only", spec,
            transport_seed=int(seed), outcome_namespace=str(loss["outcome_namespace"]),  # type: ignore[index]
        )
        periodic_row.update({"arm": "periodic_k3_received_only", "transport_seed": int(seed)})
        rows.append(periodic_row)
        daily[(int(seed), "periodic_k3_received_only")] = periodic_days
        event_rows = []
        for decoder in EXPECTED_DECODERS:
            row, days = run_lossy_arm(
                fresh, model, trigger, event, decoder, spec,
                transport_seed=int(seed), outcome_namespace=str(loss["outcome_namespace"]),  # type: ignore[index]
            )
            arm = f"shared_r25_{decoder}"
            row.update({"arm": arm, "transport_seed": int(seed)})
            rows.append(row)
            daily[(int(seed), arm)] = days
            event_rows.append(row)
        if any(
            len({str(row[field]) for row in event_rows}) != 1
            for field in ("action_sha256", "transport_sha256", *NUMERIC_WORK)
        ):
            raise AssertionError("fresh decoder changed the action or transport tape")
    if len(rows) != int(config["matrix"]["expected_loss_rows"]):  # type: ignore[index]
        raise AssertionError("Beijing fresh loss row count changed")

    def group(arm: str) -> tuple[list[dict], list[list[float]]]:
        selected = [row for row in rows if row["arm"] == arm]
        return selected, [daily[(int(row["transport_seed"]), arm)] for row in selected]

    aggregates, comparisons = {}, {}
    reference_rows, reference_days = group("periodic_k3_received_only")
    aggregates["periodic_k3_received_only"] = _mean_rows(reference_rows)
    for decoder in EXPECTED_DECODERS:
        arm = f"shared_r25_{decoder}"
        arm_rows, arm_days = group(arm)
        aggregates[arm] = _mean_rows(arm_rows)
        comparisons[f"{decoder}_vs_periodic"] = _paired_comparison(
            arm_rows, reference_rows, arm_days, reference_days,
            bootstrap_seed=2026090700 + EXPECTED_DECODERS.index(decoder),
        )
    reliable_event, reliable_event_days = run_access_arm(
        fresh, model, trigger, *ranges["fresh_evaluation"],
        "shared_r25_status_slots", (0, 4, 8),
    )
    reliable_incumbent, reliable_incumbent_days = run_access_arm(
        fresh, model, trigger, *ranges["fresh_evaluation"],
        "covariance_available_k3_probe_grant", (0, 4, 8),
    )
    replay_event, _ = run_lossy_arm(
        fresh, model, trigger, event, "loss_label_oracle", LossSpec(1.0, 0),
        transport_seed=0, outcome_namespace=str(loss["outcome_namespace"]),  # type: ignore[index]
    )
    if not math.isclose(
        float(replay_event["full_field_mse"]), float(reliable_event["full_field_mse"]),
        rel_tol=0.0, abs_tol=1e-14,
    ):
        raise AssertionError("fresh reliable replay diverged from the parent implementation")
    candidate = aggregates["shared_r25_naive_silence"]
    oracle = aggregates["shared_r25_loss_label_oracle"]
    periodic_mean = aggregates["periodic_k3_received_only"]
    candidate_gain = _gain(candidate["full_field_mse"], periodic_mean["full_field_mse"])
    oracle_gain = _gain(oracle["full_field_mse"], periodic_mean["full_field_mse"])
    candidate_rows, candidate_days = group("shared_r25_naive_silence")
    incumbent_rows = [reliable_incumbent for _ in EXPECTED_SEEDS]
    incumbent_days = [reliable_incumbent_days for _ in EXPECTED_SEEDS]
    comparisons["naive_silence_vs_reliable_incumbent"] = _paired_comparison(
        candidate_rows, incumbent_rows, candidate_days, incumbent_days,
        bootstrap_seed=2026090710,
    )
    conservative = {
        "full_field_mse_gain": _gain(candidate["full_field_mse"], float(reliable_incumbent["full_field_mse"])),
        "tx_ratio": candidate["total_tx_bytes"] / float(reliable_incumbent["tx_frame_bytes"]),
        "rx_ratio": candidate["total_rx_bytes"] / float(reliable_incumbent["rx_frame_bytes"]),
        "listener_ratio": candidate["total_listener_slot_node_units"]
        / float(reliable_incumbent["total_listener_slot_node_units"]),
        "maximum_node_tx_ratio": candidate["maximum_node_tx_attempts"]
        / float(reliable_incumbent["maximum_node_tx_frames"]),
        "boundary": "lossy_candidate_vs_reliable_incumbent_is_conservative_not_matched_radio",
    }
    decision_cfg = config["decision"]
    candidate_cmp = comparisons["naive_silence_vs_periodic"]
    incumbent_cmp = comparisons["naive_silence_vs_reliable_incumbent"]
    checks = {
        "candidate_gain_vs_periodic": candidate_gain
        >= float(decision_cfg["minimum_candidate_gain_over_periodic"]),  # type: ignore[index]
        "candidate_gain_vs_incumbent": conservative["full_field_mse_gain"]
        >= float(decision_cfg["minimum_candidate_gain_over_reliable_covariance_incumbent"]),  # type: ignore[index]
        "candidate_near_reliable_event": (
            candidate["full_field_mse"] / float(reliable_event["full_field_mse"]) - 1.0
        ) <= float(decision_cfg["maximum_candidate_mse_degradation_from_reliable_event"]),  # type: ignore[index]
        "candidate_retains_oracle_gain": candidate_gain / oracle_gain
        >= float(decision_cfg["minimum_retention_of_oracle_gain"]),  # type: ignore[index]
        "candidate_seed_robust": candidate_cmp["positive_transport_seeds"]
        >= int(decision_cfg["minimum_positive_transport_seeds"]),  # type: ignore[index]
        "candidate_intervals_positive": candidate_cmp["paired_seed_bootstrap_95"][0] > 0
        and candidate_cmp["paired_daily_bootstrap_95"][0] > 0,
        "incumbent_daily_interval_positive": incumbent_cmp["paired_daily_bootstrap_95"][0] > 0,
        "candidate_work_below_incumbent": all(
            conservative[key] <= 1.0 for key in (
                "tx_ratio", "rx_ratio", "listener_ratio", "maximum_node_tx_ratio",
            )
        ),
    }
    return {
        "schema": "autorole.beijing_pm25_loss_fresh.result.v1",
        "matrix_rows": rows,
        "aggregates": aggregates,
        "comparisons": comparisons,
        "reliable_controls": {
            "shared_r25_status_slots": reliable_event,
            "covariance_available_k3_probe_grant": reliable_incumbent,
            "shared_r25_daily_mse": reliable_event_days,
            "covariance_incumbent_daily_mse": reliable_incumbent_days,
        },
        "mechanism": {
            "candidate_gain_vs_periodic": candidate_gain,
            "oracle_gain_vs_periodic": oracle_gain,
            "candidate_retention_of_oracle_gain": candidate_gain / oracle_gain,
            "candidate_mse_degradation_from_reliable_event": (
                candidate["full_field_mse"] / float(reliable_event["full_field_mse"]) - 1.0
            ),
            "event_action_sha256": event.action_sha256,
            "periodic_action_sha256": periodic.action_sha256,
        },
        "conservative_incumbent_comparison": conservative,
        "checks": checks,
        "decision": (
            "BEIJING_ONE_RETRY_FRESH_TEMPORAL_SUPPORTED"
            if all(checks.values()) else "BEIJING_ONE_RETRY_FRESH_TEMPORAL_FAILED"
        ),
        "boundaries": {
            "fresh_evaluation_opened": True,
            "no_fit_selection_tuning_or_rerun": True,
            "loss_label_oracle_admission_eligible": False,
            "native_radio_evidence": False,
        },
    }


__all__ = ["load_loss_fresh_config", "run_loss_fresh"]
