"""Frozen configuration for the consumed FlockLab packet-semantics matrix."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from autorole.data.flocklab_sky_trace import JULY_OCTOBER_COMMON_NODE_IDS


@dataclass(frozen=True)
class PacketSemanticsConfig:
    task_id: str
    base_config_path: str
    output_json: str
    packet_months: tuple[tuple[str, int], ...]
    relay_node_ids: tuple[int, ...]
    prefix_packets: int
    suffix_packets: int
    phase_offsets: tuple[int, ...]
    prior_strengths: tuple[float, ...]
    fixed_modes: tuple[str, ...]
    adaptive_modes: tuple[str, ...]
    two_stage_counts: tuple[int, ...]
    two_stage_modes: tuple[str, ...]
    two_stage_widths: tuple[int, ...]
    two_stage_prior_strengths: tuple[float, ...]
    information_transmissions: int
    source_broadcasts: int
    relay_reports: int
    total_modeled_transmissions: int
    cases: int
    sla_quantiles: tuple[float, ...]
    tail_fractions: tuple[float, ...]
    min_improvement: float
    min_case_wins: int
    min_oracle_headroom: float

    def validate(self) -> None:
        if self.task_id != "flocklab_native_packet_semantics_matrix_v1":
            raise ValueError("packet-semantics task identity changed")
        if self.base_config_path != "configs/tasks/flocklab_persistent_periodic_probe_consumed.yaml":
            raise ValueError("packet-semantics base config changed")
        if self.packet_months != (("2019-10", 130), ("2019-11", 108), ("2019-12", 100)):
            raise ValueError("packet-semantics consumed month boundary changed")
        if self.relay_node_ids != (1, 2, 3, 11, 15, 20, 23, 25, 26, 32):
            raise ValueError("packet-semantics relay roster changed")
        if (self.prefix_packets, self.suffix_packets) != (32, 68):
            raise ValueError("packet-semantics prefix/suffix cut changed")
        if self.phase_offsets != (0, 5, 10, 15, 20, 25):
            raise ValueError("packet-semantics native packet phases changed")
        if self.prior_strengths != (2.0, 8.0, 32.0, 128.0):
            raise ValueError("packet-semantics prior grid changed")
        if self.fixed_modes != ("uniform", "incidence", "prior_weak"):
            raise ValueError("packet-semantics fixed mechanism roster changed")
        if self.adaptive_modes != (
            "missing_incidence", "missing_selected", "route_ambiguity",
        ):
            raise ValueError("packet-semantics adaptive mechanism roster changed")
        if self.two_stage_counts != (2, 3) or self.two_stage_modes != (
            "variance_incidence", "selected_incidence", "route_ambiguity",
        ) or self.two_stage_widths != (2, 3, 4):
            raise ValueError("packet-semantics two-stage roster changed")
        if self.two_stage_prior_strengths != (0.0, 2.0):
            raise ValueError("packet-semantics two-stage prior roster changed")
        if (
            self.information_transmissions,
            self.source_broadcasts,
            self.relay_reports,
            self.total_modeled_transmissions,
        ) != (32, 16, 16, 3264):
            raise ValueError("packet-semantics matched work changed")
        if self.cases != 6 or self.sla_quantiles != (0.70, 0.75, 0.80, 0.85, 0.90):
            raise ValueError("packet-semantics evaluation roster changed")
        if self.tail_fractions != (0.10, 0.20, 0.25) or (
            self.min_improvement, self.min_case_wins, self.min_oracle_headroom
        ) != (0.05, 5, 0.10):
            raise ValueError("packet-semantics decision gate changed")


def load_packet_semantics_config(path: str | Path) -> PacketSemanticsConfig:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != (
        "autorole.flocklab_native_packet_semantics_matrix.v1"
    ):
        raise ValueError("invalid packet-semantics config schema")
    source = document.get("source")
    matrix = document.get("matrix")
    work = document.get("work")
    evaluation = document.get("evaluation")
    boundary = document.get("information_boundary")
    if not all(isinstance(row, dict) for row in (source, matrix, work, evaluation, boundary)):
        raise ValueError("incomplete packet-semantics config")
    expected_source = {
        "platform": "sky",
        "development_month": "2019-07",
        "development_retained_tests": 223,
        "common_node_ids": list(JULY_OCTOBER_COMMON_NODE_IDS),
        "packet_stream_length": 100,
    }
    expected_matrix = {
        "task": "measured_link_counterfactual_two_hop_suffix_product",
        "candidate_selection": "lowest_mean_loss_on_2019_11_only",
        "strong_reference_selection": "lowest_mean_loss_on_2019_11_only",
        "report_payload": "sixteen_source_reception_bits_within_eight_byte_strobe",
        "adaptive_reports": "ten_one_per_relay_then_six_sequential_retries",
        "diagnostic_controls": [
            "relay_identity_remap", "independent_edge_prefix_rotation",
            "previous_test_routes", "dedicated_listener_k1_k2",
        ],
        "listener_pool": "nodes_outside_fit_selected_source_roster",
    }
    expected_boundary = {
        "all_months_are_consumed_exploratory_data": True,
        "selection_uses_only_2019_11": True,
        "validation_uses_only_2019_12_after_selection": True,
        "native_packet_order_preserved": True,
        "iid_bernoulli_resampling_used": False,
        "joint_report_model_is_counterfactual_not_recorded_multihop_traffic": True,
        "current_suffix_oracles_are_privileged": True,
        "january_or_later_opened": False,
        "learner_simulator_hardware_used": False,
    }
    if any(source.get(key) != value for key, value in expected_source.items()):
        raise ValueError("packet-semantics source boundary changed")
    if any(matrix.get(key) != value for key, value in expected_matrix.items()):
        raise ValueError("packet-semantics mechanism semantics changed")
    if any(boundary.get(key) != value for key, value in expected_boundary.items()):
        raise ValueError("packet-semantics information boundary changed")
    months = source.get("packet_months")
    if not isinstance(months, dict):
        raise ValueError("missing packet-semantics month roster")
    config = PacketSemanticsConfig(
        task_id=str(document.get("task_id")),
        base_config_path=str(document.get("base_config")),
        output_json=str(document.get("output_json")),
        packet_months=tuple((str(key), int(value)) for key, value in months.items()),
        relay_node_ids=tuple(int(value) for value in matrix.get("relay_node_ids", ())),
        prefix_packets=int(matrix.get("prefix_packets", -1)),
        suffix_packets=int(matrix.get("suffix_packets", -1)),
        phase_offsets=tuple(int(value) for value in matrix.get("native_packet_phase_offsets", ())),
        prior_strengths=tuple(float(value) for value in matrix.get("prior_strengths", ())),
        fixed_modes=tuple(str(value) for value in matrix.get("fixed_report_modes", ())),
        adaptive_modes=tuple(str(value) for value in matrix.get("adaptive_report_modes", ())),
        two_stage_counts=tuple(int(value) for value in matrix.get("two_stage_initial_counts", ())),
        two_stage_modes=tuple(str(value) for value in matrix.get("two_stage_score_modes", ())),
        two_stage_widths=tuple(int(value) for value in matrix.get("two_stage_focus_widths", ())),
        two_stage_prior_strengths=tuple(
            float(value) for value in matrix.get("two_stage_prior_strengths", ())
        ),
        information_transmissions=int(work.get("information_transmissions_per_test", -1)),
        source_broadcasts=int(work.get("joint_source_broadcasts", -1)),
        relay_reports=int(work.get("joint_relay_reports", -1)),
        total_modeled_transmissions=int(work.get("total_modeled_link_transmissions", -1)),
        cases=int(evaluation.get("chronological_cases", -1)),
        sla_quantiles=tuple(float(value) for value in evaluation.get("sla_quantiles", ())),
        tail_fractions=tuple(float(value) for value in evaluation.get("tail_fractions", ())),
        min_improvement=float(evaluation.get("minimum_legal_improvement", -1)),
        min_case_wins=int(evaluation.get("minimum_case_wins", -1)),
        min_oracle_headroom=float(evaluation.get("minimum_both_hop_oracle_headroom", -1)),
    )
    config.validate()
    return config


__all__ = ["PacketSemanticsConfig", "load_packet_semantics_config"]
