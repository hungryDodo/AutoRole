"""Frozen boundary for the consumed native opportunistic-forwarding pilot."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class OpportunisticPilotConfig:
    task_id: str
    base_config_path: str
    output_json: str
    retained_tests: tuple[tuple[str, int], ...]
    prefix_packets: int
    suffix_packets: int
    payload_bytes: int
    alignment_offsets: tuple[int, ...]
    candidate_sizes: tuple[int, ...]
    priority_estimators: tuple[str, ...]
    primary_candidate: str
    reference: str
    secondary_candidate: str
    probe_transmissions: int
    route_command_hops: int
    block_ack_hops: int
    source_task_transmissions: int
    relay_forward_capacity: int
    cases: int
    minimum_improvement: float
    minimum_case_wins: int

    def validate(self) -> None:
        if self.task_id != "flocklab_native_opportunistic_forwarding_pilot_v1":
            raise ValueError("opportunistic pilot identity changed")
        if self.base_config_path != "configs/tasks/flocklab_native_packet_semantics_matrix.yaml":
            raise ValueError("opportunistic pilot base changed")
        if self.retained_tests != (
            ("2019-07", 223), ("2019-10", 130), ("2019-11", 108), ("2019-12", 100),
        ):
            raise ValueError("opportunistic pilot source roster changed")
        if (self.prefix_packets, self.suffix_packets, self.payload_bytes) != (32, 68, 8):
            raise ValueError("opportunistic packet task changed")
        if self.alignment_offsets != (0, 5, 10, 15, 20, 25):
            raise ValueError("opportunistic alignment roster changed")
        if self.candidate_sizes != (1, 2, 3) or self.priority_estimators != (
            "historical_prior", "uniform_32", "selected_two_stage_32",
        ):
            raise ValueError("opportunistic mechanism roster changed")
        if (
            self.primary_candidate,
            self.reference,
            self.secondary_candidate,
        ) != (
            "selected_two_stage_32_receiver_priority_k2",
            "selected_two_stage_32_receiver_priority_k1",
            "selected_two_stage_32_receiver_priority_k3",
        ):
            raise ValueError("opportunistic decision arms changed")
        if (
            self.probe_transmissions,
            self.route_command_hops,
            self.block_ack_hops,
            self.source_task_transmissions,
            self.relay_forward_capacity,
        ) != (32, 2, 2, 1088, 1088):
            raise ValueError("opportunistic work boundary changed")
        if (self.cases, self.minimum_improvement, self.minimum_case_wins) != (6, 0.05, 5):
            raise ValueError("opportunistic decision gate changed")


def _require_mapping(parent: dict, key: str) -> dict:
    value = parent.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"opportunistic config section {key} is missing")
    return value


def load_opportunistic_pilot_config(path: str | Path) -> OpportunisticPilotConfig:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != (
        "autorole.flocklab_native_opportunistic_forwarding_pilot.v1"
    ):
        raise ValueError("invalid opportunistic pilot schema")
    source = _require_mapping(document, "source")
    task = _require_mapping(document, "task")
    mechanisms = _require_mapping(document, "mechanisms")
    work = _require_mapping(document, "work")
    evaluation = _require_mapping(document, "evaluation")
    boundary = _require_mapping(document, "information_boundary")
    expected_source = {
        "platform": "sky",
        "fit_month": "2019-07",
        "history_month": "2019-10",
        "mechanism_selection_month": "2019-11",
        "consumed_pilot_month": "2019-12",
        "packet_stream_length": 100,
    }
    expected_task = {
        "semantics": "measured_broadcast_receiver_set_then_counterfactual_relay_to_sink_forward",
        "simultaneous_native_boundary": "source_to_candidate_receivers_only",
        "separate_sender_slot_boundary": "relay_to_sink_bits_are_cyclically_aligned_counterfactuals",
    }
    expected_mechanisms = {
        "selected_two_stage": {
            "initial_count": 2,
            "score_mode": "variance_incidence",
            "focus_width": 3,
            "prior_strength": 0.0,
        },
        "fixed_fit_control": "per_source_priority_permutation_minimum_mean_loss_on_2019_11",
        "controls": [
            "k1_anchored_fallback_k2_k3", "dummy_listener_k2_k3",
            "deterministic_round_robin_k2_k3",
            "optimistic_duplicate_forwarding_k2_k3", "static_single_route_retry_k2_k3",
            "independent_receiver_suffix_rotation",
        ],
        "diagnostics": [
            "full_prefix_320_priority_k1_k2_k3", "exact_suffix_priority_k1_k2_k3",
            "per_packet_both_hop_oracle_k3",
        ],
    }
    expected_work = {
        "candidate_listen_windows_per_k": {1: 1088, 2: 2176, 3: 3264},
        "sink_listen_windows_priority": 1088,
        "route_command_candidate_id_bytes_per_k": {1: 16, 2: 32, 3: 48},
        "perfect_priority_suppression_is_modeled_not_measured": True,
        "physical_frame_airtime_energy_and_collision_are_unaccounted": True,
    }
    expected_evaluation = {
        "require_positive_paired_block_interval": True,
        "primary_requires_exact_common_tx_capacity": True,
        "resource_admission_requires_no_worse_all_work_axes": True,
        "open_fresh_month_after_consumed_pilot": False,
    }
    expected_boundary = {
        "all_months_are_consumed_exploratory_data": True,
        "december_was_inspected_during_engineering_screen": True,
        "retained_run_is_confirmatory_or_fresh": False,
        "current_source_packet_reception_is_local_to_each_candidate": True,
        "selected_forwarder_uses_only_predeclared_priority_and_current_own_reception": True,
        "current_untransmitted_second_hop_outcomes_visible": False,
        "second_hop_streams_are_reused_per_source_link_templates_not_a_joint_network_timeline": True,
        "full_prefix_320_is_accounted_or_admission_eligible": False,
        "exact_suffix_and_per_packet_oracles_are_causal": False,
        "independent_rotation_preserves_each_edge_suffix_marginal": True,
        "recorded_real_multihop_traffic": False,
        "january_or_later_opened": False,
        "learner_simulator_firmware_hardware_used": False,
    }
    for actual, expected, label in (
        (source, expected_source, "source"), (task, expected_task, "task"),
        (mechanisms, expected_mechanisms, "mechanisms"), (work, expected_work, "work"),
        (evaluation, expected_evaluation, "evaluation"),
        (boundary, expected_boundary, "boundary"),
    ):
        if any(actual.get(key) != value for key, value in expected.items()):
            raise ValueError(f"opportunistic {label} boundary changed")
    retained = source.get("retained_tests")
    if not isinstance(retained, dict):
        raise ValueError("opportunistic retained-test roster is missing")
    config = OpportunisticPilotConfig(
        task_id=str(document.get("task_id")),
        base_config_path=str(document.get("base_config")),
        output_json=str(document.get("output_json")),
        retained_tests=tuple((str(key), int(value)) for key, value in retained.items()),
        prefix_packets=int(task.get("prefix_packets", -1)),
        suffix_packets=int(task.get("suffix_packets", -1)),
        payload_bytes=int(task.get("payload_bytes", -1)),
        alignment_offsets=tuple(int(value) for value in task.get("second_hop_alignment_offsets", ())),
        candidate_sizes=tuple(int(value) for value in mechanisms.get("candidate_sizes", ())),
        priority_estimators=tuple(str(value) for value in mechanisms.get("matched_priority_estimators", ())),
        primary_candidate=str(mechanisms.get("frozen_primary_candidate")),
        reference=str(mechanisms.get("matched_reference")),
        secondary_candidate=str(mechanisms.get("secondary_candidate")),
        probe_transmissions=int(work.get("probe_transmissions", -1)),
        route_command_hops=int(work.get("route_command_link_hops_per_source", -1)),
        block_ack_hops=int(work.get("block_ack_link_hops_per_source", -1)),
        source_task_transmissions=int(work.get("source_task_transmissions", -1)),
        relay_forward_capacity=int(work.get("relay_forward_capacity", -1)),
        cases=int(evaluation.get("chronological_cases", -1)),
        minimum_improvement=float(evaluation.get("minimum_task_improvement", -1)),
        minimum_case_wins=int(evaluation.get("minimum_case_wins", -1)),
    )
    config.validate()
    return config


__all__ = ["OpportunisticPilotConfig", "load_opportunistic_pilot_config"]
