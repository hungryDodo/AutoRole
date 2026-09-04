"""Frozen boundary for the consumed adaptive receiver-set pilot."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class AdaptiveReceiverConfig:
    task_id: str
    base_config_path: str
    output_json: str
    retained_tests: tuple[tuple[str, int], ...]
    prefix_packets: int
    suffix_packets: int
    payload_bytes: int
    sources: int
    offsets: tuple[int, ...]
    budgets: tuple[int, ...]
    primary_budget: int
    cases: int
    minimum_improvement: float
    minimum_case_wins: int
    minimum_adaptive_improvement: float
    minimum_adaptive_case_wins: int
    extra_listen_reduction: float

    def validate(self) -> None:
        if self.task_id != "flocklab_native_adaptive_receiver_set_pilot_v1":
            raise ValueError("adaptive receiver task identity changed")
        if self.base_config_path != (
            "configs/tasks/flocklab_native_opportunistic_forwarding_pilot.yaml"
        ):
            raise ValueError("adaptive receiver base config changed")
        if self.retained_tests != (
            ("2019-07", 223), ("2019-10", 130),
            ("2019-11", 108), ("2019-12", 100),
        ):
            raise ValueError("adaptive receiver source roster changed")
        if (
            self.prefix_packets, self.suffix_packets, self.payload_bytes, self.sources,
        ) != (32, 68, 8, 16):
            raise ValueError("adaptive receiver packet task changed")
        if self.offsets != (0, 5, 10, 15, 20, 25):
            raise ValueError("adaptive receiver alignment roster changed")
        if self.budgets != (0, 4, 5, 6, 8, 16) or self.primary_budget != 6:
            raise ValueError("adaptive receiver budget roster changed")
        if (
            self.cases, self.minimum_improvement, self.minimum_case_wins,
            self.minimum_adaptive_improvement, self.minimum_adaptive_case_wins,
            self.extra_listen_reduction,
        ) != (6, 0.05, 5, 0.05, 5, 0.50):
            raise ValueError("adaptive receiver decision gate changed")


def _section(document: dict, key: str) -> dict:
    value = document.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"adaptive receiver section {key} is missing")
    return value


def load_adaptive_receiver_config(path: str | Path) -> AdaptiveReceiverConfig:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != (
        "autorole.flocklab_native_adaptive_receiver_set_pilot.v1"
    ):
        raise ValueError("invalid adaptive receiver schema")
    source = _section(document, "source")
    task = _section(document, "task")
    mechanisms = _section(document, "mechanisms")
    information = _section(document, "information")
    work = _section(document, "work")
    evaluation = _section(document, "evaluation")
    boundaries = _section(document, "boundaries")
    expected_source = {
        "platform": "sky", "fit_month": "2019-07", "history_month": "2019-10",
        "mechanism_fit_month": "2019-11", "consumed_pilot_month": "2019-12",
    }
    expected_task = {
        "receiver_set_selected_before_each_suffix_packet": True,
        "delivery_scored_only_after_source_and_selected_relay_success": True,
    }
    expected_mechanisms = {
        "priority_estimator": "selected_two_stage_32",
        "parallel_families": [
            "fit_exact_static_source_subset", "causal_expected_anypath_top_m_per_block",
            "history_only_activation_current_priority_top_m",
            "deterministic_equal_budget_temporal_rotation",
            "fit_exact_selective_retry", "current_suffix_oracle_top_m",
        ],
        "references": [
            "always_k1", "always_k2", "always_k3", "static_retry2", "static_retry3",
        ],
        "suppression_sensitivity": [
            "perfect_priority", "native_link_hearing", "no_suppression_flood",
        ],
    }
    expected_information = {
        "source_to_relay_priors": "fit_and_history_months_only",
        "relay_to_sink_current_state": "exactly_32_current_prefix_probes",
        "fit_exact_source_rank": "full_2019_11_suffix_only",
        "causal_expected_rank": (
            "analytic_first_hop_prior_times_current_second_hop_estimate"
        ),
        "receiver_outcomes_for_decision": "current_local_reception_only",
        "current_suffix_oracle_is_selectable": False,
        "december_outcomes_already_inspected": True,
    }
    expected_work = {
        "probe_transmissions": 32, "source_task_transmissions": 1088,
        "primary_listen_windows": 1088,
        "always_k2_extra_backup_listen_windows": 1088,
        "route_command_link_hops_per_source": 2,
        "block_ack_link_hops_per_source": 2,
        "record_requested_realized_and_coordination_axes_separately": True,
        "candidate_listen_windows_are_not_energy": True,
        "native_suppression_hearing_is_counterfactual_not_joint_timeline": True,
        "selective_retry_reuses_overlapping_suffix_bits_as_counterfactual_attempts": True,
        "collision_airtime_energy_and_latency_are_unmeasured": True,
    }
    expected_evaluation = {
        "require_positive_paired_block_interval": True,
        "compare_whole_vectors_without_scalarizing_work": True,
        "open_fresh_month_after_pilot": False,
    }
    expected_boundaries = {
        "all_months_are_consumed_exploratory_data": True,
        "retained_result_is_fresh_or_confirmatory": False,
        "second_hop_streams_are_per_source_link_templates_not_a_joint_network_timeline": True,
        "perfect_priority_suppression_is_measured": False,
        "simulator_learner_firmware_hardware_used": False,
        "january_or_later_opened": False,
    }
    for actual, expected, label in (
        (source, expected_source, "source"), (task, expected_task, "task"),
        (mechanisms, expected_mechanisms, "mechanisms"),
        (information, expected_information, "information"), (work, expected_work, "work"),
        (evaluation, expected_evaluation, "evaluation"),
        (boundaries, expected_boundaries, "boundaries"),
    ):
        if any(actual.get(key) != value for key, value in expected.items()):
            raise ValueError(f"adaptive receiver {label} boundary changed")
    retained = source.get("retained_tests")
    if not isinstance(retained, dict):
        raise ValueError("adaptive receiver retained tests are missing")
    config = AdaptiveReceiverConfig(
        task_id=str(document.get("task_id")),
        base_config_path=str(document.get("base_config")),
        output_json=str(document.get("output_json")),
        retained_tests=tuple((str(key), int(value)) for key, value in retained.items()),
        prefix_packets=int(task.get("prefix_packets", -1)),
        suffix_packets=int(task.get("suffix_packets", -1)),
        payload_bytes=int(task.get("payload_bytes", -1)),
        sources=int(task.get("sources", -1)),
        offsets=tuple(int(value) for value in task.get("second_hop_alignment_offsets", ())),
        budgets=tuple(int(value) for value in mechanisms.get("backup_source_budgets", ())),
        primary_budget=int(mechanisms.get("frozen_primary_budget", -1)),
        cases=int(evaluation.get("chronological_cases", -1)),
        minimum_improvement=float(evaluation.get("minimum_task_improvement", -1)),
        minimum_case_wins=int(evaluation.get("minimum_case_wins", -1)),
        minimum_adaptive_improvement=float(
            evaluation.get("minimum_adaptive_improvement_over_fit_static", -1)
        ),
        minimum_adaptive_case_wins=int(
            evaluation.get("minimum_adaptive_case_wins", -1)
        ),
        extra_listen_reduction=float(
            evaluation.get("required_reduction_of_extra_listening_vs_always_k2", -1)
        ),
    )
    config.validate()
    return config


__all__ = ["AdaptiveReceiverConfig", "load_adaptive_receiver_config"]
