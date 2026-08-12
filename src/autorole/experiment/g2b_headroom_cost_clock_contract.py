"""Design-only synthetic cost/clock profile for the G2b headroom preflight.

The values produced here are deterministic simulator accounting units.  They are not
measured, calibrated, estimated, or otherwise relabelled nRF52840 cycles.  The pure
derivation helper exists to make the frozen arithmetic attackable before a later fixed
runner binds the policy trace; its output is deliberately inadmissible as experiment
evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import hmac
import json
from pathlib import Path
from typing import Final

import yaml

from autorole.experiment.g2b_persistent_fault_simulator_ledger import DecisionEvent


PROJECT_ROOT: Final = Path(__file__).resolve().parents[3]
CONTRACT_PATH: Final = PROJECT_ROOT / "configs/experiments/g2b_headroom_cost_clock_contract_v1.yaml"
EXPECTED_CONTRACT_SHA256: Final = "1ccc1d2c2c92b9e0479588b34db7e0db5808a5c970181f4a2e443eb83d46f1a7"
EXPECTED_SEMANTIC_SHA256: Final = "51522006ae62403427e3c36b4e23ac575cbf1f50612b1f22010a8cae09a8e289"
CLAIM: Final = "simulator_accounting_units_not_measured_mcu_cycles"
REFERENCE_PATH: Final = {
    "fixed_budget_static_h1_p24": "p24",
    "fixed_budget_static_h1_p34": "p34",
}
CANDIDATE_ID: Final = "causal_ack_mask_ewma_h1"
REMOTE_PATHS: Final = ("p24", "p34")
VIRTUAL_FREQUENCY_HZ: Final = 64_000_000
MAX_INTERMEDIATE: Final = 9_223_372_036_854_775_807
PRIMITIVE_UNITS: Final = {
    "static_route_selection": 8,
    "causal_ewma_selected_edge_delivery_update": 14,
    "causal_selected_source_availability_update": 8,
    "causal_path_score_per_path": 6,
    "causal_path_argmax_and_canonical_tie_break": 8,
    "causal_zero_score_fallback_test": 4,
    "selected_source_mask_gate": 4,
    "sense_head": 24,
    "query_head": 12,
    "respond_head": 12,
    "relay_head_per_executed_chain_hop": 12,
    "fuse_task_head": 96,
    "role_head_per_node": 16,
    "role_state_write_per_changed_coordinate": 4,
    "tx_attempt_prepare_base": 10,
    "tx_attempt_prepare_per_frame_byte": 1,
    "rx_delivered_parse_base": 8,
    "rx_delivered_parse_per_frame_byte": 1,
    "retry_control_per_retry_attempt": 6,
}
SOURCE_BINDINGS: Final = {
    "parent_contract": ("configs/experiments/g2b_actor_observable_persistent_fault_v1.yaml", "74a564ffe5b93a0045267214553273849c6ab978bc6a1a473b17e29f738f92cb"),
    "metric_contract": ("configs/experiments/g2b_headroom_metric_contract_v1.yaml", "c566598581d9730b6d280bba3f2f38b25ed3596cc12a21220f6fc9e4cc32b104"),
    "event_ledger": ("src/autorole/experiment/g2b_persistent_fault_simulator_ledger.py", "dd625e802197df7670bb876237f764bba3772fd54f793cced2fcfae4e37d0ba1"),
    "runtime": ("src/autorole/experiment/g2b_persistent_fault_simulator_runtime.py", "bd6d984a2072239f2cb30a44e03306007d31358397d68f126ecfdf2495bdff5d"),
    "policy_core": ("src/autorole/experiment/g2b_headroom_core.py", "c43fdc446c77dc25b990f3efba69f84323e62f3998477942913efef1007248c6"),
    "unresolved_accounting_parent": ("src/autorole/experiment/g2b_headroom_accounting.py", "893611b9a75d2333d64ca9885c5adcdf24a4e5f6cd691fa1a32160fe2df07a0d"),
    "environment_lock": ("uv.lock", "899a6e2f840dbe607a4bf39a9ab302ddef0d8fa92d501ca0d5066ea195c5f07a"),
}


class _UniqueSafeLoader(yaml.SafeLoader):
    pass


def _unique_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False) -> dict[object, object]:
    result: dict[object, object] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in result:
            raise ValueError(f"duplicate YAML key: {key}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueSafeLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _exact_tree(actual: object, expected: object, path: str = "contract") -> None:
    if type(actual) is not type(expected):
        raise ValueError(f"{path} type changed")
    if isinstance(expected, dict):
        if tuple(actual) != tuple(expected):
            raise ValueError(f"{path} keys or key order changed")
        for key in expected:
            _exact_tree(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError(f"{path} list length changed")
        for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
            _exact_tree(left, right, f"{path}[{index}]")
    elif actual != expected:
        raise ValueError(f"{path} value changed")


def _read_yaml(path: Path) -> dict[str, object]:
    document = yaml.load(path.read_text(), Loader=_UniqueSafeLoader)
    if not isinstance(document, dict):
        raise ValueError("cost/clock contract must be a mapping")
    return document


def _require_keys(value: object, names: str, path: str) -> None:
    expected = frozenset(names.split())
    if not isinstance(value, dict) or frozenset(value) != expected:
        raise ValueError(f"{path} schema changed")


def _independent_semantics(document: dict[str, object]) -> None:
    _require_keys(
        document,
        "schema schema_version contract_id classification risk claim route_evaluation "
        "source_bindings evidence_boundary compute_profile radio_profile latency_profile "
        "trace_contract cost_scope gate_identity execution",
        "contract",
    )
    _require_keys(document["route_evaluation"], "selected alternatives", "route_evaluation")
    for index, alternative in enumerate(document["route_evaluation"]["alternatives"]):
        _require_keys(alternative, "id disposition", f"route_evaluation.alternatives[{index}]")
    _require_keys(document["source_bindings"], " ".join(SOURCE_BINDINGS), "source_bindings")
    for name, binding in document["source_bindings"].items():
        _require_keys(binding, "path sha256", f"source_bindings.{name}")
    _require_keys(
        document["evidence_boundary"],
        "accounting_unit evidence_class measured_mcu_cycles calibrated_energy "
        "host_elapsed_time_used decision_event_timestamps_used hardware_or_network "
        "paper_eligible admissible_after_design_validation",
        "evidence_boundary",
    )
    _require_keys(
        document["compute_profile"],
        "virtual_frequency_hz maximum_intermediate_integer overflow_rule primitive_units "
        "method_rules compute_cycle_field_semantics",
        "compute_profile",
    )
    _require_keys(document["compute_profile"]["primitive_units"], " ".join(PRIMITIVE_UNITS), "primitive_units")
    _require_keys(
        document["compute_profile"]["method_rules"],
        "static_reference causal_candidate equal_task_head_costs_across_methods "
        "fuse_task_head_rule query_respond_relay_source role_head_rule source_mask_rule fallback_rule",
        "method_rules",
    )
    _require_keys(
        document["radio_profile"],
        "virtual_phy_bitrate_bits_per_second fixed_radio_setup_us_per_attempt "
        "attempt_listen_time_us inter_attempt_turnaround_us inter_frame_turnaround_us "
        "query response maximum_retries_per_end_to_end_frame attempt_airtime_us "
        "attempt_span_us ordering tx_rule rx_rule retry_rule failed_query_rule",
        "radio_profile",
    )
    _require_keys(document["radio_profile"]["query"], "header_bytes payload_bytes frame_bytes", "radio.query")
    _require_keys(document["radio_profile"]["response"], "header_bytes payload_bytes frame_bytes", "radio.response")
    _require_keys(
        document["latency_profile"],
        "clock source caller_started_completed_us dag_stages compute_work_aggregation "
        "conversion empty_radio_path no_phantom_response",
        "latency_profile",
    )
    _require_keys(
        document["trace_contract"],
        "runtime_event_requirement runtime_event_seal_is_clock_authority "
        "policy_trace_requirement candidate_trace_fields selection_join episode_replay "
        "source_mask_join admissibility",
        "trace_contract",
    )
    _require_keys(
        document["cost_scope"],
        "primary_faulted_rollout_costs matched_no_fault_counterfactual_costs "
        "rejected_projection_and_fallback_alternatives reference_normalizers "
        "candidate_primary_costs tx_rx_retry_listen thresholds_unchanged",
        "cost_scope",
    )
    _require_keys(
        document["gate_identity"],
        "reference_ids candidate_id task_loss_relative_improvement_min "
        "fault_recovery_auc_relative_improvement_min minimum_joint_seed_wins "
        "maximum_total_normalized_cost_increase pass_rule",
        "gate_identity",
    )
    _require_keys(
        document["execution"],
        "execute_authorized ready_to_execute approval_artifact result_artifact blockers forbidden",
        "execution",
    )
    if (
        document.get("schema") != "autorole.g2b-headroom-cost-clock-contract"
        or type(document.get("schema_version")) is not int
        or document["schema_version"] != 1
        or document.get("contract_id") != "g2b_headroom_cost_clock_contract_v1"
        or document.get("classification") != "design_only_synthetic_simulator_accounting_profile"
        or document.get("risk") != "high_scientific_design"
        or document.get("claim") != CLAIM
    ):
        raise ValueError("independent contract identity changed")
    route = document["route_evaluation"]
    _exact_tree(route, {
        "selected": "exact_logical_primitives_times_predeclared_target_like_unit_table",
        "alternatives": [
            {"id": "exact_logical_primitives_times_predeclared_target_like_unit_table", "disposition": "selected_minimal_deterministic_falsifiable"},
            {"id": "host_wall_clock_time", "disposition": "rejected_nondeterministic_scheduler_and_host_confound"},
            {"id": "c_reference_instruction_accounting", "disposition": "rejected_extra_compiler_and_reference_implementation_confound"},
        ],
    }, "route_evaluation")
    expected_sources = {
        name: {"path": path, "sha256": digest}
        for name, (path, digest) in SOURCE_BINDINGS.items()
    }
    _exact_tree(document["source_bindings"], expected_sources, "source_bindings")
    evidence = document["evidence_boundary"]
    _exact_tree(evidence, {
        "accounting_unit": "synthetic_target_like_compute_unit",
        "evidence_class": "deterministic_simulator_accounting_only",
        "measured_mcu_cycles": False, "calibrated_energy": False,
        "host_elapsed_time_used": False, "decision_event_timestamps_used": False,
        "hardware_or_network": False, "paper_eligible": False,
        "admissible_after_design_validation": False,
    }, "evidence_boundary")
    compute = document["compute_profile"]
    if (
        type(compute.get("virtual_frequency_hz")) is not int
        or compute["virtual_frequency_hz"] != VIRTUAL_FREQUENCY_HZ
        or type(compute.get("maximum_intermediate_integer")) is not int
        or compute["maximum_intermediate_integer"] != MAX_INTERMEDIATE
        or compute.get("overflow_rule") != "reject_before_integer_add_or_multiply"
    ):
        raise ValueError("compute clock or overflow semantics changed")
    _exact_tree(compute["primitive_units"], PRIMITIVE_UNITS, "primitive_units")
    _exact_tree(compute["method_rules"], {
        "static_reference": "static_route_selection_every_step",
        "causal_candidate": "score_both_paths_argmax_and_fallback_test_every_step_plus_selected_edge_delivery_and availability_update_only_when_the_previous_step_selected_a_remote_path",
        "equal_task_head_costs_across_methods": True,
        "fuse_task_head_rule": "exactly_once_per_method_step_including_missing_input_and_h0_fallback",
        "query_respond_relay_source": "exact_executed_FrameEvent_chain_not_authorization_tuple",
        "role_head_rule": "all_five_nodes_every_step_then_charge_only_changed_coordinate_writes",
        "source_mask_rule": "charge_one_selected_source_gate_for_any_selected_remote_path",
        "fallback_rule": "no_source_gate_query_respond_or_radio_when_selected_path_is_null",
    }, "method_rules")
    if compute.get("compute_cycle_field_semantics") != "sum_of_executed_synthetic_compute_units_across_all_five_nodes":
        raise ValueError("compute field semantics changed")
    radio = document["radio_profile"]
    _exact_tree(radio, {
        "virtual_phy_bitrate_bits_per_second": 1_000_000,
        "fixed_radio_setup_us_per_attempt": 20, "attempt_listen_time_us": 100,
        "inter_attempt_turnaround_us": 16, "inter_frame_turnaround_us": 24,
        "query": {"header_bytes": 9, "payload_bytes": 1, "frame_bytes": 10},
        "response": {"header_bytes": 9, "payload_bytes": 8, "frame_bytes": 17},
        "maximum_retries_per_end_to_end_frame": 2,
        "attempt_airtime_us": "fixed_setup_plus_ceil_frame_bits_times_1e6_divided_by_bitrate",
        "attempt_span_us": "max_attempt_listen_time_and_attempt_airtime",
        "ordering": "exact_FrameEvent_order_then_attempt_tuple_order",
        "tx_rule": "every_attempt_charges_full_header_plus_payload_and_tx_prepare",
        "rx_rule": "only_delivered_attempt_charges_full_frame_rx_and_rx_parse",
        "retry_rule": "retry_index_greater_than_zero_charges_retry_diagnostic_and_retry_control",
        "failed_query_rule": "absent_response_FrameEvent_means_zero_response_or_phantom_radio_cost",
    }, "radio_profile")
    latency = document["latency_profile"]
    if (
        latency.get("clock") != "fixed_virtual_64000000_hz_simulator_clock"
        or latency.get("source") != "sealed_frame_attempts_plus_rederived_compute_schedule_only"
        or latency.get("caller_started_completed_us") != "ignored_even_when_event_sealed"
        or latency.get("compute_work_aggregation") != "sum_across_nodes_for_compute_field_but_never_for_latency"
        or latency.get("conversion") != "ceil_total_critical_path_virtual_ticks_times_1e6_divided_by_virtual_frequency"
        or latency.get("no_phantom_response") is not True
    ):
        raise ValueError("latency source or critical-path semantics changed")
    _exact_tree(latency["dag_stages"], [
        "policy_compute_on_node4",
        "maximum_of_five_concurrent_pre_radio_action_compute_paths",
        "serialized_frame_attempt_tx_compute_airtime_rx_compute_with_frozen_turnarounds",
        "one_common_fuse_task_head_on_node4_including_missing_input",
    ], "latency.dag_stages")
    if latency.get("empty_radio_path") != "zero_radio_ticks":
        raise ValueError("empty radio latency changed")
    trace = document["trace_contract"]
    if (
        trace.get("runtime_event_requirement") != "integrity_sealed_DecisionEvent_with_zero_caller_compute_cycles"
        or trace.get("runtime_event_seal_is_clock_authority") is not False
        or trace.get("policy_trace_requirement") != "source_bound_replay_of_exact_policy_core_and_actor_legal_prior_state"
        or trace.get("selection_join") != "selected_path_must_equal_event_proposal_and_executed_frame_path"
        or trace.get("episode_replay") != "previous_selected_path_at_t_equals_selected_path_at_t_minus_1_with_null_at_t0"
        or trace.get("source_mask_join") != "selected_source_current_local_mask_must_match_proposed_sense_respond_gate"
    ):
        raise ValueError("source-bound trace semantics changed")
    _exact_tree(trace["candidate_trace_fields"], [
        "previous_selected_path", "delayed_ack_t_minus_1_or_older",
        "prior_message_age_receipt_mask", "updated_delivery_ewma",
        "updated_source_availability", "both_path_scores", "selected_path_or_h0_fallback",
    ], "candidate_trace_fields")
    if trace.get("admissibility") != "no_record_is_evidence_until_fixed_source_bound_runner_rederives_both_event_and_policy_trace":
        raise ValueError("trace admissibility changed")
    _exact_tree(document["cost_scope"], {
        "primary_faulted_rollout_costs": "included",
        "matched_no_fault_counterfactual_costs": "diagnostic_only_excluded_from_primary_normalizers",
        "rejected_projection_and_fallback_alternatives": "excluded",
        "reference_normalizers": "faulted_executed_p24_or_p34_arm_only",
        "candidate_primary_costs": "faulted_executed_candidate_arm_only",
        "tx_rx_retry_listen": "rederived_from_every_exact_attempt",
        "thresholds_unchanged": True,
    }, "cost_scope")
    _exact_tree(document["gate_identity"], {
        "reference_ids": ["fixed_budget_static_h1_p24", "fixed_budget_static_h1_p34"],
        "candidate_id": CANDIDATE_ID,
        "task_loss_relative_improvement_min": 0.08,
        "fault_recovery_auc_relative_improvement_min": 0.10,
        "minimum_joint_seed_wins": 2,
        "maximum_total_normalized_cost_increase": 0.02,
        "pass_rule": "all_conjuncts_separately_against_both_references",
    }, "gate_identity")
    _exact_tree(document["execution"], {
        "execute_authorized": False, "ready_to_execute": False,
        "approval_artifact": None, "result_artifact": None,
        "blockers": [
            "fixed_source_bound_runner_has_not_integrated_event_and_policy_trace_rederivation",
            "independent_execution_approval_absent",
        ],
        "forbidden": ["rollout", "outcome", "training", "hardware", "network", "artifact_write"],
    }, "execution")


def load_g2b_headroom_cost_clock_contract(path: Path | None = None) -> dict[str, object]:
    """Load and strictly validate the design without executing any schedule."""

    target = CONTRACT_PATH if path is None else Path(path)
    raw = target.read_bytes()
    if sha256(raw).hexdigest() != EXPECTED_CONTRACT_SHA256:
        raise ValueError("cost/clock raw contract SHA-256 changed")
    document = _read_yaml(target)
    if sha256(_canonical(document)).hexdigest() != EXPECTED_SEMANTIC_SHA256:
        raise ValueError("cost/clock semantic SHA-256 changed")
    if target.resolve() != CONTRACT_PATH.resolve():
        _exact_tree(document, _read_yaml(CONTRACT_PATH), "cost_clock_contract")
    _independent_semantics(document)
    for name, (relative, expected) in SOURCE_BINDINGS.items():
        if sha256((PROJECT_ROOT / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"source binding mismatch: {name}")
    return document


def _checked_add(left: int, right: int) -> int:
    if type(left) is not int or type(right) is not int or left < 0 or right < 0:
        raise ValueError("synthetic units must be exact non-negative integers")
    if left > MAX_INTERMEDIATE - right:
        raise OverflowError("synthetic accounting addition exceeds int64")
    return left + right


def _checked_mul(left: int, right: int) -> int:
    if type(left) is not int or type(right) is not int or left < 0 or right < 0:
        raise ValueError("synthetic units must be exact non-negative integers")
    if left and right > MAX_INTERMEDIATE // left:
        raise OverflowError("synthetic accounting multiplication exceeds int64")
    return left * right


def _ceil_div(numerator: int, denominator: int) -> int:
    if type(numerator) is not int or type(denominator) is not int or numerator < 0 or denominator <= 0:
        raise ValueError("ceil division requires exact non-negative numerator and positive denominator")
    return _checked_add(numerator, denominator - 1) // denominator


def _verify_event(decision: DecisionEvent) -> None:
    if not isinstance(decision, DecisionEvent) or any(decision.compute_cycles_by_node):
        raise ValueError("profile requires one authoritative event with zero caller compute cycles")
    capability = getattr(decision, "_runtime_capability", None)
    secret = getattr(capability, "secret", None)
    if not isinstance(secret, bytes):
        raise ValueError("decision lacks its runtime integrity capability")
    actual = hmac.new(secret, _canonical(decision.as_dict()), sha256).hexdigest()
    if not hmac.compare_digest(actual, decision._integrity_seal):
        raise ValueError("decision integrity seal mismatch")


@dataclass(frozen=True)
class DesignOnlyStepAccounting:
    claim: str
    evidence_admissible: bool
    method_id: str
    selected_path: str | None
    compute_cycles: int
    compute_cycles_by_node: tuple[int, ...]
    synthetic_decision_latency_us: int
    tx_byte_hop: int
    rx_byte_hop: int
    listen_time_us: int
    retry_attempt: int
    frame_attempts: int


def derive_design_only_frame_head_units(decision: DecisionEvent) -> tuple[int, ...]:
    """Count action-head units from realized frame chains, including reached relays."""

    _verify_event(decision)
    values = [0] * 5
    for frame in decision.frames:
        for hop in frame.executed_chain:
            key = {
                "query": "query_head",
                "respond": "respond_head",
                "relay": "relay_head_per_executed_chain_hop",
            }[hop.action_head]
            values[hop.node_id] = _checked_add(values[hop.node_id], PRIMITIVE_UNITS[key])
    return tuple(values)


def derive_design_only_step_accounting(
    decision: DecisionEvent,
    *,
    method_id: str,
    previous_selected_path: str | None,
) -> DesignOnlyStepAccounting:
    """Attackable arithmetic only; a later runner must bind and replay the policy trace."""

    _verify_event(decision)
    selected = decision.proposed_actions[4].query
    if method_id in REFERENCE_PATH:
        if selected != REFERENCE_PATH[method_id] or previous_selected_path is not None:
            raise ValueError("static reference selection/state differs from its frozen path")
        policy_cycles = PRIMITIVE_UNITS["static_route_selection"]
    elif method_id == CANDIDATE_ID:
        if selected not in (*REMOTE_PATHS, None) or previous_selected_path not in (*REMOTE_PATHS, None):
            raise ValueError("candidate selection trace contains an unknown path")
        if decision.step == 0 and previous_selected_path is not None:
            raise ValueError("candidate step zero must start from null previous selection")
        policy_cycles = _checked_add(
            _checked_mul(2, PRIMITIVE_UNITS["causal_path_score_per_path"]),
            _checked_add(PRIMITIVE_UNITS["causal_path_argmax_and_canonical_tie_break"], PRIMITIVE_UNITS["causal_zero_score_fallback_test"]),
        )
        if previous_selected_path is not None:
            policy_cycles = _checked_add(policy_cycles, _checked_add(
                PRIMITIVE_UNITS["causal_ewma_selected_edge_delivery_update"],
                PRIMITIVE_UNITS["causal_selected_source_availability_update"],
            ))
    else:
        raise ValueError("unknown headroom method")

    compute = [0] * 5
    compute[4] = policy_cycles
    pre = [0] * 5
    for node, (previous_role, action) in enumerate(zip(decision.previous_roles, decision.executed_actions, strict=True)):
        pre[node] = PRIMITIVE_UNITS["role_head_per_node"]
        changed = sum(left != right for left, right in zip(previous_role, action.role, strict=True))
        pre[node] = _checked_add(pre[node], _checked_mul(changed, PRIMITIVE_UNITS["role_state_write_per_changed_coordinate"]))
        if action.sense:
            pre[node] = _checked_add(pre[node], PRIMITIVE_UNITS["sense_head"])
    if selected is not None:
        source = int(selected[1])
        proposal = decision.proposed_actions[source]
        if proposal.sense != (proposal.respond == selected):
            raise ValueError("selected source mask gate does not match sense/respond proposal")
        pre[source] = _checked_add(pre[source], PRIMITIVE_UNITS["selected_source_mask_gate"])

    tx_bytes = rx_bytes = listen = retries = attempts_total = 0
    communication_ticks = 0
    frame_head_units = derive_design_only_frame_head_units(decision)
    for node, units in enumerate(frame_head_units):
        pre[node] = _checked_add(pre[node], units)
    for frame_index, frame in enumerate(decision.frames):
        expected = (9, 1, 10) if frame.flow_kind == "query" else (9, 8, 17)
        if (frame.header_bytes, frame.payload_bytes, frame.frame_bytes) != expected:
            raise ValueError("frame bytes differ from the frozen query/response protocol")
        if frame_index:
            communication_ticks = _checked_add(communication_ticks, _checked_mul(24, 64))
        for attempt_index, attempt in enumerate(frame.attempts):
            if attempt.listen_time_us != 100:
                raise ValueError("attempt listen time differs from the frozen simulator profile")
            if attempt_index:
                communication_ticks = _checked_add(communication_ticks, _checked_mul(16, 64))
            tx = _checked_add(PRIMITIVE_UNITS["tx_attempt_prepare_base"], _checked_mul(frame.frame_bytes, PRIMITIVE_UNITS["tx_attempt_prepare_per_frame_byte"]))
            if attempt.retry_index > 0:
                tx = _checked_add(tx, PRIMITIVE_UNITS["retry_control_per_retry_attempt"])
                retries = _checked_add(retries, 1)
            rx = 0
            if attempt.delivered:
                rx = _checked_add(PRIMITIVE_UNITS["rx_delivered_parse_base"], _checked_mul(frame.frame_bytes, PRIMITIVE_UNITS["rx_delivered_parse_per_frame_byte"]))
            compute[attempt.edge[0]] = _checked_add(compute[attempt.edge[0]], tx)
            compute[attempt.edge[1]] = _checked_add(compute[attempt.edge[1]], rx)
            airtime = _checked_add(20, _ceil_div(_checked_mul(_checked_mul(frame.frame_bytes, 8), 1_000_000), 1_000_000))
            span = max(100, airtime)
            communication_ticks = _checked_add(communication_ticks, _checked_add(tx, _checked_add(_checked_mul(span, 64), rx)))
            tx_bytes = _checked_add(tx_bytes, frame.frame_bytes)
            if attempt.delivered:
                rx_bytes = _checked_add(rx_bytes, frame.frame_bytes)
            listen = _checked_add(listen, attempt.listen_time_us)
            attempts_total = _checked_add(attempts_total, 1)

    for node in range(5):
        compute[node] = _checked_add(compute[node], pre[node])
    # The task head is a matched workload, including the missing-input/fallback branch.
    # Runtime ``fuse`` gates valid payload availability, not whether the metric-side task
    # workload is charged; conditioning this cost on delivery would make methods unequal.
    fuse_cycles = PRIMITIVE_UNITS["fuse_task_head"]
    compute[4] = _checked_add(compute[4], fuse_cycles)
    critical_ticks = _checked_add(policy_cycles, max(pre))
    critical_ticks = _checked_add(critical_ticks, communication_ticks)
    critical_ticks = _checked_add(critical_ticks, fuse_cycles)
    total_compute = 0
    for value in compute:
        total_compute = _checked_add(total_compute, value)
    latency_us = _ceil_div(_checked_mul(critical_ticks, 1_000_000), VIRTUAL_FREQUENCY_HZ)
    return DesignOnlyStepAccounting(
        CLAIM, False, method_id, selected, total_compute, tuple(compute), latency_us,
        tx_bytes, rx_bytes, listen, retries, attempts_total,
    )


__all__ = [
    "CANDIDATE_ID", "CLAIM", "CONTRACT_PATH", "DesignOnlyStepAccounting",
    "EXPECTED_CONTRACT_SHA256", "EXPECTED_SEMANTIC_SHA256", "MAX_INTERMEDIATE",
    "PRIMITIVE_UNITS", "derive_design_only_frame_head_units",
    "derive_design_only_step_accounting",
    "load_g2b_headroom_cost_clock_contract",
]
