"""Frozen boundary for the consumed native burst-feedback ceiling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class BurstFeedbackConfig:
    task_id: str
    base_config_path: str
    output_json: str
    retained_tests: tuple[tuple[str, int], ...]
    prefix_packets: int
    suffix_packets: int
    payload_bytes: int
    sources: int
    offsets: tuple[int, ...]
    budget: int
    leases: tuple[int, ...]
    budget_modes: tuple[str, ...]
    cases: int
    minimum_gain: float
    minimum_case_wins: int
    ack_payload_bytes: int
    ack_link_hops: int

    def validate(self) -> None:
        if self.task_id != "flocklab_native_burst_feedback_ceiling_v1":
            raise ValueError("burst-feedback task identity changed")
        if self.base_config_path != (
            "configs/tasks/flocklab_native_adaptive_receiver_set_pilot.yaml"
        ):
            raise ValueError("burst-feedback parent changed")
        if self.retained_tests != (
            ("2019-07", 223), ("2019-10", 130),
            ("2019-11", 108), ("2019-12", 100),
        ):
            raise ValueError("burst-feedback source roster changed")
        if (
            self.prefix_packets, self.suffix_packets, self.payload_bytes,
            self.sources, self.budget,
        ) != (32, 68, 8, 16, 6):
            raise ValueError("burst-feedback task changed")
        if self.offsets != (0, 5, 10, 15, 20, 25):
            raise ValueError("burst-feedback phase roster changed")
        if self.leases != (1, 2, 4, 8, 16):
            raise ValueError("burst-feedback lease roster changed")
        if self.budget_modes != ("sparse", "static_fill"):
            raise ValueError("burst-feedback budget modes changed")
        if (
            self.cases, self.minimum_gain, self.minimum_case_wins,
            self.ack_payload_bytes, self.ack_link_hops,
        ) != (6, 0.05, 5, 1, 2):
            raise ValueError("burst-feedback decision or work boundary changed")


def _mapping(document: dict, key: str) -> dict:
    value = document.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"burst-feedback section {key} is missing")
    return value


def load_burst_feedback_config(path: str | Path) -> BurstFeedbackConfig:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != (
        "autorole.flocklab_native_burst_feedback_ceiling.v1"
    ):
        raise ValueError("invalid burst-feedback schema")
    source = _mapping(document, "source")
    task = _mapping(document, "task")
    mechanisms = _mapping(document, "mechanisms")
    information = _mapping(document, "information")
    work = _mapping(document, "work")
    evaluation = _mapping(document, "evaluation")
    boundaries = _mapping(document, "boundaries")
    lineage = _mapping(document, "lineage")
    expected = {
        "source": {
            "platform": "sky", "fit_month": "2019-07", "history_month": "2019-10",
            "mechanism_fit_month": "2019-11", "consumed_pilot_month": "2019-12",
        },
        "task": {"all_source_packets_remain_in_denominator": True},
        "mechanisms": {
            "ack_priority": "longest_remaining_lease_then_fit_static_rank",
            "failure_update": "actual_end_to_end_delivery_of_executed_action",
            "lease_update": "failure_at_t_activates_packets_t_plus_1_through_t_plus_L",
            "exact_oracle": "top6_realized_k2_minus_k1_delivery_delta_per_packet",
            "exact_oracle_tie_break": "fit_static_rank",
            "references": [
                "always_k1", "fit_static_top6", "always_k2",
                "fit_selective_retry_top6",
            ],
        },
        "information": {
            "action_at_packet_t_uses_ack_through": "t_minus_1",
            "same_packet_outcome_hidden": True, "exact_oracle_selectable": False,
            "ack_feedback": "optimistic_reliable_logical_ceiling_not_measured_reverse_link",
            "static_source_rank": "full_2019_11_suffix_fit_then_frozen",
            "december_outcomes_already_inspected": True,
        },
        "work": {
            "source_packets_per_test_phase": 1088,
            "per_packet_ack_decisions_for_causal_arms": 1088,
            "ack_timeout_listen_window_per_source_packet": True,
            "record_backup_listens_switches_source_relay_sink_and_feedback_separately": True,
            "no_energy_airtime_collision_or_joint_reverse_link_claim": True,
        },
        "evaluation": {
            "require_positive_paired_block_interval": True,
            "oracle_must_pass_before_any_packet_route_continuation": True,
            "compare_mechanisms_in_one_paired_matrix": True,
            "open_fresh_month_after_pilot": False,
        },
        "boundaries": {
            "all_months_are_consumed_exploratory_data": True,
            "retained_result_is_fresh_or_confirmatory": False,
            "second_hop_streams_are_per_source_link_templates_not_a_joint_network_timeline": True,
            "feedback_reverse_path_is_not_replayed": True,
            "simulator_learner_firmware_hardware_used": False,
            "january_or_later_opened": False,
        },
        "lineage": {
            "adaptive_receiver_evidence_id": "autorole-p1r-flocklab-native-adaptive-receiver-set-pilot-v1-20260903",
            "prior_selected_feedback_negative_ids": [
                "autorole-p1r-flocklab-kl-ucb-plus-december-confirmation-20260901",
                "autorole-p1r-flocklab-factorized-selected-hop-teacher-20260901",
            ],
        },
    }
    actual = {
        "source": source, "task": task, "mechanisms": mechanisms,
        "information": information, "work": work, "evaluation": evaluation,
        "boundaries": boundaries, "lineage": lineage,
    }
    for section, fields in expected.items():
        if any(actual[section].get(key) != value for key, value in fields.items()):
            raise ValueError(f"burst-feedback {section} boundary changed")
    retained = source.get("retained_tests")
    if not isinstance(retained, dict):
        raise ValueError("burst-feedback retained tests are missing")
    config = BurstFeedbackConfig(
        task_id=str(document.get("task_id")),
        base_config_path=str(document.get("base_config")),
        output_json=str(document.get("output_json")),
        retained_tests=tuple((str(key), int(value)) for key, value in retained.items()),
        prefix_packets=int(task.get("prefix_packets", -1)),
        suffix_packets=int(task.get("suffix_packets", -1)),
        payload_bytes=int(task.get("payload_bytes", -1)),
        sources=int(task.get("sources", -1)),
        offsets=tuple(int(value) for value in task.get("second_hop_alignment_offsets", ())),
        budget=int(task.get("backup_sources_per_packet", -1)),
        leases=tuple(int(value) for value in mechanisms.get("ack_lease_packets", ())),
        budget_modes=tuple(str(value) for value in mechanisms.get("ack_budget_modes", ())),
        cases=int(evaluation.get("chronological_cases", -1)),
        minimum_gain=float(evaluation.get("minimum_gain_over_fit_static", -1)),
        minimum_case_wins=int(evaluation.get("minimum_case_wins", -1)),
        ack_payload_bytes=int(work.get("ack_payload_bytes", -1)),
        ack_link_hops=int(work.get("minimum_ack_link_hops_per_success", -1)),
    )
    config.validate()
    return config


__all__ = ["BurstFeedbackConfig", "load_burst_feedback_config"]
