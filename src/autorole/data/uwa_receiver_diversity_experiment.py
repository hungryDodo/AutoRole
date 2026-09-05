"""Bounded UWA receiver-diversity root-cause experiment."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import yaml

from autorole.data.uwa_receiver_diversity import (
    PolicyResult,
    build_scheduled_update_proxy,
    filter_recoverable,
    fit_static_receivers,
    packet_interval_profile,
    paired_comparison,
    select_periodic_policy,
    simulate_policy,
    split_opportunities,
)
from autorole.data.uwa_underground_farm import JointLoad


SCHEMA = "autorole.uwa-receiver-diversity-root-cause.v1"


def load_config(path: str | Path) -> dict[str, object]:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        raise ValueError("unexpected UWA receiver-diversity config schema")
    split = payload.get("split")
    mechanism = payload.get("mechanism")
    gate = payload.get("gate")
    if not isinstance(split, dict) or split.get("fractions") != [0.5, 0.25, 0.25]:
        raise ValueError("UWA receiver-diversity split changed")
    if not isinstance(mechanism, dict):
        raise ValueError("missing UWA receiver mechanism")
    periods = mechanism.get("probe_periods")
    windows = mechanism.get("probe_windows")
    if periods != [16, 32, 64, 128] or windows != [1, 2, 4, 8, 16, 32]:
        raise ValueError("UWA receiver probe grid changed")
    if mechanism.get("maximum_extra_active_receiver_fraction") != 0.065:
        raise ValueError("UWA receiver probe budget changed")
    if mechanism.get("block_packets") != 256:
        raise ValueError("UWA receiver block size changed")
    if not isinstance(gate, dict) or gate.get("minimum_failure_reduction") != 0.15:
        raise ValueError("UWA receiver gate changed")
    return payload


def _policy_row(result: PolicyResult) -> Mapping[str, object]:
    return {
        "policy_id": result.policy_id,
        "mode": result.mode,
        "probe_period": result.probe_period,
        "probe_window": result.probe_window,
        "action_sha256": result.action_sha256,
        "admission_eligible": result.admission_eligible,
        "metrics": result.metrics,
    }


def _receiver_rates(rows) -> Mapping[str, object]:
    result = {}
    for station, values in rows.items():
        count = len(values)
        receiver1 = sum(row.receiver1_seen for row in values)
        receiver2 = sum(row.receiver2_seen for row in values)
        recoverable = sum(row.recoverable for row in values)
        result[str(station)] = {
            "opportunities": count,
            "receiver1_successes": receiver1,
            "receiver2_successes": receiver2,
            "recoverable_opportunities": recoverable,
            "receiver1_success_rate": receiver1 / count,
            "receiver2_success_rate": receiver2 / count,
            "hindsight_better_receiver": 1 if receiver1 >= receiver2 else 2,
        }
    return result


def _global_static_receiver(rows) -> Mapping[int, int]:
    receiver1 = sum(row.receiver1_seen for values in rows.values() for row in values)
    receiver2 = sum(row.receiver2_seen for values in rows.values() for row in values)
    selected = 1 if receiver1 >= receiver2 else 2
    return {station: selected for station in rows}


def _run_controls(
    audit, fit_static, selected_static, selected_global, selected: PolicyResult, *, block_packets: int,
) -> tuple[dict[str, PolicyResult], PolicyResult]:
    period = int(selected.probe_period or 0)
    window = int(selected.probe_window or 0)
    controls = {
        "fit_static": simulate_policy(
            audit, fit_static, policy_id="fit_static", mode="static",
            block_packets=block_packets, admission_eligible=False,
        ),
        "mechanism_select_static": simulate_policy(
            audit, selected_static, policy_id="mechanism_select_static", mode="static",
            block_packets=block_packets, admission_eligible=False,
        ),
        "mechanism_select_global_static": simulate_policy(
            audit, selected_global, policy_id="mechanism_select_global_static", mode="static",
            block_packets=block_packets, admission_eligible=False,
        ),
        "always_receiver_1": simulate_policy(
            audit, selected_static, policy_id="always_receiver_1", mode="always_receiver_1",
            block_packets=block_packets, admission_eligible=False,
        ),
        "always_receiver_2": simulate_policy(
            audit, selected_static, policy_id="always_receiver_2", mode="always_receiver_2",
            block_packets=block_packets, admission_eligible=False,
        ),
        "failure_switch": simulate_policy(
            audit, selected_static, policy_id="failure_switch", mode="failure_switch",
            block_packets=block_packets, admission_eligible=False,
        ),
        "matched_probe_information_masked": simulate_policy(
            audit, selected_static, policy_id="matched_probe_information_masked",
            mode="periodic_probe_masked", probe_period=period, probe_window=window,
            block_packets=block_packets, admission_eligible=False,
        ),
        "both_receivers": simulate_policy(
            audit, selected_static, policy_id="both_receivers", mode="both_receivers",
            block_packets=block_packets, admission_eligible=False,
        ),
    }
    candidate = simulate_policy(
        audit, selected_static, policy_id="scheduled_clock_periodic_probe_adaptive",
        mode="periodic_probe_adaptive", probe_period=period, probe_window=window,
        block_packets=block_packets, admission_eligible=False,
    )
    return controls, candidate


def run_experiment(source: JointLoad, config: Mapping[str, object]) -> dict[str, object]:
    mechanism = config["mechanism"]
    gate = config["gate"]
    assert isinstance(mechanism, dict) and isinstance(gate, dict)
    block_packets = int(mechanism["block_packets"])
    opportunities = build_scheduled_update_proxy(source)
    phases = split_opportunities(opportunities)
    fit_static = fit_static_receivers(phases.fit)
    selected_static = fit_static_receivers(phases.mechanism_select)
    selected_global = _global_static_receiver(phases.mechanism_select)
    selected, selection_table = select_periodic_policy(
        phases.mechanism_select, selected_static,
        periods=tuple(mechanism["probe_periods"]),
        windows=tuple(mechanism["probe_windows"]),
        maximum_extra_fraction=float(mechanism["maximum_extra_active_receiver_fraction"]),
        block_packets=block_packets, admission_eligible=False,
    )
    controls, candidate = _run_controls(
        phases.development_audit, fit_static, selected_static, selected_global, selected,
        block_packets=block_packets,
    )
    reference = controls["mechanism_select_static"]
    masked = controls["matched_probe_information_masked"]
    versus_reference = paired_comparison(candidate, reference)
    versus_masked = paired_comparison(candidate, masked)
    fixed_control_names = (
        "fit_static", "mechanism_select_static", "mechanism_select_global_static",
        "always_receiver_1", "always_receiver_2",
    )
    strongest_fixed_name = max(
        fixed_control_names, key=lambda name: (controls[name].metrics["successes"], name),
    )
    strongest_fixed = controls[strongest_fixed_name]
    versus_strongest_fixed = paired_comparison(candidate, strongest_fixed)

    hidden_select_rows = filter_recoverable(phases.mechanism_select)
    hidden_audit_rows = filter_recoverable(phases.development_audit)
    hidden_selected, hidden_table = select_periodic_policy(
        hidden_select_rows, selected_static,
        periods=tuple(mechanism["probe_periods"]),
        windows=tuple(mechanism["probe_windows"]),
        maximum_extra_fraction=float(mechanism["maximum_extra_active_receiver_fraction"]),
        block_packets=block_packets, admission_eligible=False,
    )
    hidden_reference = simulate_policy(
        hidden_audit_rows, selected_static, policy_id="hidden_union_clock_selected_static",
        mode="static", block_packets=block_packets, admission_eligible=False,
    )
    hidden_masked = simulate_policy(
        hidden_audit_rows, selected_static, policy_id="hidden_union_clock_probe_masked",
        mode="periodic_probe_masked", probe_period=hidden_selected.probe_period,
        probe_window=hidden_selected.probe_window, block_packets=block_packets,
        admission_eligible=False,
    )
    hidden_candidate = simulate_policy(
        hidden_audit_rows, selected_static, policy_id="hidden_union_clock_probe_adaptive",
        mode="periodic_probe_adaptive", probe_period=hidden_selected.probe_period,
        probe_window=hidden_selected.probe_window, block_packets=block_packets,
        admission_eligible=False,
    )
    hidden_comparison = paired_comparison(hidden_candidate, hidden_reference)

    phase_receiver_rates = {
        "fit": _receiver_rates(phases.fit),
        "mechanism_select": _receiver_rates(phases.mechanism_select),
        "development_audit": _receiver_rates(phases.development_audit),
    }
    reversed_stations = [
        station for station in fit_static
        if fit_static[station]
        != phase_receiver_rates["development_audit"][str(station)]["hindsight_better_receiver"]
    ]

    checks = {
        "failure_reduction_meets_minimum": (
            versus_reference["failure_reduction"] is not None
            and versus_reference["failure_reduction"] >= float(gate["minimum_failure_reduction"])
        ),
        "conditional_failure_reduction_meets_minimum": (
            versus_reference["conditional_failure_reduction"] is not None
            and versus_reference["conditional_failure_reduction"]
            >= float(gate["minimum_conditional_failure_reduction"])
        ),
        "adaptive_beats_matched_information_masked": int(versus_masked["success_delta"]) > 0,
        "adaptive_beats_every_predeclared_fixed_control": (
            int(versus_strongest_fixed["success_delta"]) > 0
        ),
        "probe_budget_met": (
            candidate.metrics["dual_probe_rate"]
            <= float(mechanism["maximum_extra_active_receiver_fraction"]) + 1.0e-12
        ),
        "station_nonworse_met": (
            versus_reference["station_nonworse"] >= int(gate["minimum_nonworse_stations"])
        ),
        "block_direction_met": (
            versus_reference["blocks_positive_tied_negative"][0]
            > versus_reference["blocks_positive_tied_negative"][2]
        ),
    }
    passed = all(checks.values())
    counts = {
        name: {str(station): len(getattr(phases, name)[station]) for station in fit_static}
        for name in ("fit", "mechanism_select", "development_audit")
    }
    return {
        "schema": "autorole.uwa-receiver-diversity-root-cause-result.v1",
        "experiment_id": config["id"],
        "evidence_class": "development_only_packet_schedule_proxy_root_cause",
        "source_parent": config["source_parent"],
        "population": {
            "scheduled_update_proxy": (
                "Every integer packet ID inside each receiver-2 segment is an update opportunity; "
                "absence at both receivers is unavailable but not labelled radio loss."
            ),
            "policy_clock": "all scheduled-update proxy opportunities",
            "conditional_metric": "subset observed by at least one receiver; actions still use the full clock",
            "hidden_union_clock_diagnostic": "advances only when either receiver succeeded and is illegal",
            "phase_counts_by_station": counts,
        },
        "schedule_fit_profile": packet_interval_profile(source.receiver1, phases.fit),
        "receiver_rates_by_phase_and_station": phase_receiver_rates,
        "fit_static_receiver_by_station": {str(key): value for key, value in fit_static.items()},
        "mechanism_select_static_receiver_by_station": {
            str(key): value for key, value in selected_static.items()
        },
        "mechanism_select_global_receiver": selected_global[1],
        "mechanism_selection": {
            "selected_period": selected.probe_period,
            "selected_window": selected.probe_window,
            "selected_action_sha256": selected.action_sha256,
            "rows": selection_table,
        },
        "audit": {
            "controls": {name: _policy_row(value) for name, value in controls.items()},
            "candidate": _policy_row(candidate),
            "primary_reference": "mechanism_select_static",
            "strongest_predeclared_fixed_control": strongest_fixed_name,
            "candidate_versus_primary_reference": versus_reference,
            "candidate_versus_strongest_fixed_control": versus_strongest_fixed,
            "candidate_versus_information_masked": versus_masked,
        },
        "hidden_union_clock_diagnostic": {
            "admission_eligible": False,
            "reason": "The policy receives an evaluator-only signal that at least one receiver saw this packet.",
            "selected_period": hidden_selected.probe_period,
            "selected_window": hidden_selected.probe_window,
            "selection_rows": hidden_table,
            "reference": _policy_row(hidden_reference),
            "information_masked": _policy_row(hidden_masked),
            "candidate": _policy_row(hidden_candidate),
            "candidate_versus_reference": hidden_comparison,
            "candidate_versus_information_masked": paired_comparison(hidden_candidate, hidden_masked),
        },
        "root_cause": {
            "receiver_ranking_reversed_between_fit_and_audit_stations": reversed_stations,
            "scheduled_clock_candidate_success_delta_vs_primary_static": versus_reference["success_delta"],
            "scheduled_clock_candidate_success_delta_vs_strongest_fixed": versus_strongest_fixed["success_delta"],
            "scheduled_clock_information_value_success_delta_vs_masked": versus_masked["success_delta"],
            "hidden_union_clock_success_delta_vs_static": hidden_comparison["success_delta"],
            "hidden_union_clock_information_value_success_delta_vs_masked": paired_comparison(
                hidden_candidate, hidden_masked,
            )["success_delta"],
        },
        "gate": {"checks": checks, "passed": passed},
        "decision": (
            "PROMOTE_UWA_SCHEDULED_RECEIVER_ROLE_FOR_FRESH_DESIGN"
            if passed else "STOP_UWA_RECEIVER_ROLE_UNDER_OBSERVABLE_SCHEDULE_PROXY"
        ),
        "boundaries": {
            "development_only": True,
            "full_transmitter_attempt_denominator_known": False,
            "packet_id_gap_is_radio_loss": False,
            "scheduled_update_proxy_is_native_receiver_listen_energy": False,
            "hidden_union_clock_admission_eligible": False,
            "absolute_prr_energy_deployment_role_or_hardware_claim": False,
        },
    }


__all__ = ["load_config", "run_experiment"]
