"""Accounting and comparisons for the Örebro contention diagnostic."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import numpy as np


ROW_SUM_FIELDS = (
    "attempted_reports",
    "delivered_reports",
    "attempted_payload_bytes",
    "delivered_payload_bytes",
    "alarm_tx_frame_bytes",
    "sink_rx_frame_bytes",
    "feedback_tx_frame_bytes",
    "feedback_rx_frame_bytes",
    "ack_tx_frame_bytes",
    "ack_rx_frame_bytes",
    "peer_overhear_rx_frame_bytes",
    "sink_listen_slots",
    "sensor_listen_slots",
    "collision_slots",
    "collided_tx_attempts",
    "suppressed_reports",
    "contention_rounds",
)
PARETO_FIELDS = (
    "mean_decision_loss_s",
    "false_alarm_rate",
    "miss_rate",
    "attempted_payload_bytes",
    "total_tx_frame_bytes",
    "total_listen_slots",
    "maximum_completion_latency_us",
)


def resource_proxy(aggregate: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, float]:
    """Return a transparent datasheet-current proxy, never measured energy."""

    transport = config["transport"]
    byte_us = 8.0e6 / float(transport["phy_rate_bits_per_second"])
    tx_us = float(aggregate["total_tx_frame_bytes"]) * byte_us
    rx_us = (
        float(aggregate["total_listen_slots"]) * float(transport["slot_duration_us"])
        + float(aggregate["ack_rx_frame_bytes"]) * byte_us
    )
    tx_charge = tx_us * float(transport["tx_0dbm_current_mA"])
    rx_charge = rx_us * float(transport["rx_current_mA"])
    return {
        "tx_airtime_us": tx_us,
        "rx_listen_and_ack_airtime_us": rx_us,
        "datasheet_tx_charge_nC": tx_charge,
        "datasheet_rx_charge_nC": rx_charge,
        "datasheet_radio_charge_nC": tx_charge + rx_charge,
        "datasheet_radio_energy_proxy_uJ": (
            (tx_charge + rx_charge) * float(transport["supply_voltage_V"]) / 1000.0
        ),
    }


def aggregate_rows(rows: Iterable[Mapping[str, Any]], config: Mapping[str, Any]) -> dict[str, Any]:
    items = tuple(rows)
    if not items:
        raise ValueError("contention diagnostic aggregate is empty")
    latencies = [
        int(row["completion_latency_us"])
        for row in items
        if row["completion_latency_us"] is not None
    ]
    result: dict[str, Any] = {
        "case_count": len(items),
        "mean_decision_loss_s": float(np.mean([row["decision_loss_s"] for row in items])),
        "false_alarm_rate": float(np.mean([bool(row["false_alarm"]) for row in items])),
        "miss_rate": float(np.mean([bool(row["miss"]) for row in items])),
        "mean_completion_latency_us": float(np.mean(latencies)) if latencies else None,
        "maximum_completion_latency_us": max(latencies, default=None),
        **{field: sum(int(row[field]) for row in items) for field in ROW_SUM_FIELDS},
    }
    result["total_tx_frame_bytes"] = (
        result["alarm_tx_frame_bytes"]
        + result["feedback_tx_frame_bytes"]
        + result["ack_tx_frame_bytes"]
    )
    result["total_rx_frame_bytes"] = (
        result["sink_rx_frame_bytes"]
        + result["feedback_rx_frame_bytes"]
        + result["ack_rx_frame_bytes"]
        + result["peer_overhear_rx_frame_bytes"]
    )
    result["total_listen_slots"] = result["sink_listen_slots"] + result["sensor_listen_slots"]
    return {**result, **resource_proxy(result, config)}


def pair_keys(arm: Mapping[str, Any]) -> set[tuple[int, int, int, str]]:
    return {
        (
            int(row["experiment_id"]),
            int(row["monitoring_start_block"]),
            int(row["network_seed"]),
            str(row["feature_trace_sha256"]),
        )
        for row in arm["case_rows"]
    }


def assert_exact_pairing(arms: Iterable[Mapping[str, Any]]) -> None:
    items = tuple(arms)
    if not items:
        raise ValueError("contention diagnostic has no arms")
    reference = pair_keys(items[0])
    if len(reference) != len(items[0]["case_rows"]):
        raise ValueError("contention diagnostic reference has duplicate rows")
    if any(
        pair_keys(arm) != reference or len(arm["case_rows"]) != len(reference)
        for arm in items[1:]
    ):
        raise ValueError("contention diagnostic arms are not exactly paired")


def _dominates(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    comparisons = [(float(left[field]), float(right[field])) for field in PARETO_FIELDS]
    return all(a <= b for a, b in comparisons) and any(a < b for a, b in comparisons)


def compare_arms(arms: list[dict[str, Any]], config: Mapping[str, Any]) -> dict[str, Any]:
    """Compare whole arms; no metric-wise stitching is permitted."""

    by_name = {arm["identity"]: arm for arm in arms}
    if len(by_name) != len(arms):
        raise ValueError("contention diagnostic mechanism identities are not unique")
    frozen = by_name["frozen_nominal_grid_k4_phase1"]
    established = [
        arm
        for arm in arms
        if arm["identity"] not in {frozen["identity"], "fixed_train_static_k4"}
    ]
    dominators = [
        arm["identity"]
        for arm in established
        if _dominates(arm["aggregate"], frozen["aggregate"])
    ]
    frontier = [
        arm["identity"]
        for arm in arms
        if not any(
            _dominates(other["aggregate"], arm["aggregate"])
            for other in arms
            if other is not arm
        )
    ]
    byte_us = 8.0e6 / float(config["transport"]["phy_rate_bits_per_second"])
    slot_us = float(config["transport"]["slot_duration_us"])
    break_even = []
    for control in established:
        delta_tx_us = (
            float(frozen["aggregate"]["total_tx_frame_bytes"])
            - float(control["aggregate"]["total_tx_frame_bytes"])
        ) * byte_us
        delta_rx_us = (
            float(frozen["aggregate"]["total_listen_slots"])
            - float(control["aggregate"]["total_listen_slots"])
        ) * slot_us + (
            float(frozen["aggregate"]["ack_rx_frame_bytes"])
            - float(control["aggregate"]["ack_rx_frame_bytes"])
        ) * byte_us
        threshold = None
        relation = "always_lower" if delta_tx_us <= 0.0 and delta_rx_us <= 0.0 else "never_lower"
        if delta_rx_us < 0.0 < delta_tx_us:
            threshold = delta_tx_us / -delta_rx_us
            relation = "frozen_lower_when_rx_to_tx_current_ratio_above_threshold"
        elif delta_tx_us < 0.0 < delta_rx_us:
            threshold = -delta_tx_us / delta_rx_us
            relation = "frozen_lower_when_rx_to_tx_current_ratio_below_threshold"
        break_even.append(
            {
                "control": control["identity"],
                "delta_tx_airtime_us_frozen_minus_control": delta_tx_us,
                "delta_rx_airtime_us_frozen_minus_control": delta_rx_us,
                "break_even_rx_to_tx_current_ratio": threshold,
                "relation": relation,
                "datasheet_rx_to_tx_current_ratio": (
                    float(config["transport"]["rx_current_mA"])
                    / float(config["transport"]["tx_0dbm_current_mA"])
                ),
            }
        )
    proxy_controls = [
        arm["identity"]
        for arm in established
        if arm["aggregate"]["mean_decision_loss_s"]
        <= frozen["aggregate"]["mean_decision_loss_s"]
        and arm["aggregate"]["false_alarm_rate"] <= frozen["aggregate"]["false_alarm_rate"]
        and arm["aggregate"]["miss_rate"] <= frozen["aggregate"]["miss_rate"]
        and arm["aggregate"]["attempted_payload_bytes"]
        <= frozen["aggregate"]["attempted_payload_bytes"]
        and arm["aggregate"]["datasheet_radio_charge_nC"]
        <= frozen["aggregate"]["datasheet_radio_charge_nC"]
    ]
    if dominators:
        decision = "PRIOR_ART_CONTROL_DOMINATES_FIXED_GRID_CLOSE_ROUTE"
    elif proxy_controls:
        decision = "PRIOR_ART_SPANS_TASK_PAYLOAD_PROXY_FRONTIER_CLOSE_FIXED_GRID"
    else:
        decision = "NO_CONTROL_CLOSES_TRADEOFF_REQUIRE_NEW_EVALUATION_BOUNDARY"
    return {
        "decision": decision,
        "componentwise_dominators_of_frozen": dominators,
        "task_payload_and_datasheet_proxy_controls": proxy_controls,
        "pareto_fields": list(PARETO_FIELDS),
        "pareto_frontier": frontier,
        "symbolic_break_even": break_even,
        "datasheet_proxy_is_measured_energy": False,
    }


__all__ = [
    "ROW_SUM_FIELDS",
    "aggregate_rows",
    "assert_exact_pairing",
    "compare_arms",
]
