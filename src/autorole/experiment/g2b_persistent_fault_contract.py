"""Strict, data-free validation of the frozen G2b persistent-fault design."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
from typing import Any

import yaml
from yaml.events import AliasEvent


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_PATH = (
    PROJECT_ROOT
    / "configs"
    / "experiments"
    / "g2b_actor_observable_persistent_fault_v1.yaml"
)
EXPECTED_CONTRACT_SHA256 = "74a564ffe5b93a0045267214553273849c6ab978bc6a1a473b17e29f738f92cb"
EXPECTED_SEMANTIC_SHA256 = "eb6d31c797dba8054fa537796edac284f0539689d575f06f1eeebd8a02bad156"

NODE_IDS = [0, 1, 2, 3, 4]
EDGES = [[0, 1], [1, 2], [2, 4], [1, 3], [3, 4]]
ALLOWED_HOPS = [0, 1, 2, 3]
FORMAL_SEEDS = [7, 13, 23, 31, 47]
PREFLIGHT_SEEDS = [101, 103, 107]
COST_COMPONENTS = "tx_byte_hop rx_byte_hop listen_time_us retry_attempt decision_latency_us compute_cycles sense_operation role_switch_l1".split()
ACTOR_INPUTS = "local_sensor_value local_sensor_mask local_recurrent_state prior_received_messages prior_message_age prior_local_tx_outcome delayed_ack_t_minus_1_or_older local_clock_phase own_previous_executed_action fixed_neighbor_ids".split()
ACTOR_FORBIDDEN = "global_fault_label failed_node_identity_from_generator failed_edge_identity_from_generator current_ack future_ack future_sensor_or_target global_state oracle_route oracle_schedule dynamically_rebuilt_neighbor_list".split()
CRITIC_FORBIDDEN = "global_fault_label failed_node_identity_from_generator failed_edge_identity_from_generator future_ack future_sensor_or_target oracle_route oracle_schedule".split()
CRITIC_INPUTS = "all_nodes_local_sensor_value all_nodes_local_sensor_mask all_nodes_local_recurrent_state all_nodes_prior_received_messages all_nodes_prior_message_age all_nodes_prior_local_tx_outcome all_nodes_delayed_ack_t_minus_1_or_older all_nodes_local_clock_phase all_nodes_own_previous_executed_action fixed_graph_and_neighbor_ids past_realized_cost_budget_state".split()
FORBIDDEN_ENTRYPOINTS = "dataset_read processed_artifact_read checkpoint_read simulator_rollout generator_materialization training evaluation output_write approval_create result_create board radio ppk2 network".split()
ACTIONS = ["sense", "query", "respond", "relay", "fuse", "role"]
PATH_TABLE = [
    {"path_id": "p4", "source": 4, "destination": 4, "hops": 0, "nodes": [4]},
    {"path_id": "p24", "source": 2, "destination": 4, "hops": 1, "nodes": [2, 4]},
    {"path_id": "p34", "source": 3, "destination": 4, "hops": 1, "nodes": [3, 4]},
    {"path_id": "p124", "source": 1, "destination": 4, "hops": 2, "nodes": [1, 2, 4]},
    {"path_id": "p134", "source": 1, "destination": 4, "hops": 2, "nodes": [1, 3, 4]},
    {"path_id": "p0124", "source": 0, "destination": 4, "hops": 3, "nodes": [0, 1, 2, 4]},
    {"path_id": "p0134", "source": 0, "destination": 4, "hops": 3, "nodes": [0, 1, 3, 4]},
]
KILL_CRITERIA = [
    "headroom_preflight_fails_any_conjunct",
    "graph_or_route_hash_mismatch",
    "topology_or_neighbor_table_changes",
    "actor_or_critic_receives_fault_label_or_oracle_input",
    "current_or_future_ack_enters_policy_input",
    "method_schedule_or_fault_schedule_mismatch",
    "S3_or_S4_access_attempted",
    "nonfinite_loss_action_or_cost",
    "raw_cost_component_missing",
    "formal_budget_infeasible_for_all_baselines",
]
CLAIM_ALLOWLIST = [
    "frozen_design_contract_exists",
    "static_five_node_policy_graph_and_actor_observability_are_specified",
    "multihop_realized_cost_accounting_is_specified",
]
CLAIM_DENYLIST = [
    "experiment_executed",
    "headroom_established",
    "learned_recovery_established",
    "dynamic_topology_or_neighbor_selection",
    "physical_graph_measurement_or_validation",
    "production_marl",
    "int8_or_board_execution",
    "direct_radio",
    "calibrated_or_measured_energy",
    "paper_eligible_result",
]
SECTION_SHA256 = {
    "workload": "7c84c1c1c49d5bd368f59fd43660db0e508090d221ed9fab1ff314621b94107a",
    "faults": "92e5899a8117d5155b7867cab638a100b48660cf422929c343626d9b54f2d277",
    "headroom_preflight": "344a6110f15d26349c765c97f70cc9eef760ddad7d1e6ec3b38a299cfa456c2f",
    "methods": "279183c29855542ac1c5cc3da5266aa2bbd8ad1b54682a054f5fc58a00bf2135",
    "baselines": "872f7506b58f7c02af5b9fbdcae516f26fad8b483f0abe2c0d3db9160dfdab28",
    "training": "717d1af3e99a3029fa7fd4473ce7cb2b769343bff0eb792385320b9c51e9deb0",
    "schedules": "7e109d7850d552e89ba286e3d95ce831e727b61c1dc62e14dc09a120c10b98cc",
    "cost_model": "cc94fb502d139735d41aec85e0d846c196a0c7c1e309ab6210078af93da3f666",
    "metrics": "d884d6eec1095d6d5e7ac26cfc6ee11e67a2345f8970082d493d15745701bf93",
    "statistics": "979a6eb614bfd518cba2bfec0d6540407a82f38b0e744f4e5f6ec156850fffc4",
    "gates": "be6f2c00b72b92e6c15265e009a9770d10cb20ef49d1a1091c31404761efcd76",
    "stop_kill": "b5d53a07ab5254e2cbb0fe11bd4e41513cddb4a9728af72c703311987ba00b83",
    "claims": "def11d94ef2af5069128dc65c4a0260d228ca29cc5d94871d040caf77e176d2d",
}


def _keys(names: str) -> frozenset[str]:
    return frozenset(names.split())


EXACT_MAPPING_KEYS = {
    "contract": _keys(
        "schema schema_version contract_id status classification paper_eligible execution "
        "hypothesis workload topology observability faults routing headroom_preflight methods "
        "baselines training schedules cost_model metrics statistics gates stop_kill retention claims"
    ),
    "contract.execution": _keys(
        "mode execute_authorized ready_to_execute approval_artifact result_artifact "
        "simulator_executed training_executed hardware_executed forbidden_entrypoints"
    ),
    "contract.hypothesis": _keys("primary falsifier mechanism_test scope"),
    "contract.workload": _keys(
        "id source task group_output_owner episode_steps fault_onset_step "
        "persistent_until_episode_end pre_fault_steps fault_window_steps event_process "
        "node_observations target generator sealed_namespaces s3_access s4_access external_dataset_read"
    ),
    "contract.workload.generator": _keys(
        "rng dtype episode_seed_rule seed_payload_formula seed_digest_rule seed_phase_domains stream_names "
        "stream_draw_index_order stream_partition coordinate_bounds node_positions initial_position_distribution "
        "initial_heading_distribution speed_units_per_step heading_ar_coefficient "
        "heading_noise_std_rad heading_update_equation heading_wrap_interval motion_update_order "
        "boundary_rule reflection_rule event_amplitude range_floor "
        "range_decay_exponent range_signal_equation bearing_equation noise_distribution "
        "range_noise_std bearing_noise_std_rad background_mask_probability mask_draw_rule observation_clip"
    ),
    "contract.topology": _keys(
        "mode graph_semantics node_ids edges edge_direction graph_sha256 graph_hash_state policy_graph_mutable "
        "neighbor_reselection_on_fault dynamic_edge_addition_or_removal "
        "registered_edges_remain_during_fault fixed_neighbor_table "
        "same_graph_all_methods_seeds_and_budgets topology_is_search_axis"
    ),
    "contract.observability": _keys(
        "actor_inputs actor_forbidden_inputs critic_inputs critic_forbidden_inputs "
        "fault_labels_used_for_optimization generator_fault_labels_retained_only_for_stratified_audit "
        "policy_action_and_executed_action_both_logged"
    ),
    "contract.faults": _keys(
        "schedule_classes class_probabilities onset_step duration sensor_fault_eligible_nodes "
        "link_fault_eligible_edges sensor_fault_effect link_fault_effect "
        "fault_target_selection fault_target_rng_stream "
        "sensor_dropout_probability healthy_link_delivery_probability "
        "impaired_link_delivery_probability delivery_trials_independent_by_attempt "
        "maximum_retries_per_frame ack_delay_steps "
        "fault_process_hidden_from_actor_and_critic graph_and_neighbor_table_change_on_fault "
        "matched_fault_schedule_hash_required"
    ),
    "contract.routing": _keys(
        "allowed_hops hop_zero_semantics path_rule path_table path_table_sha256 "
        "path_table_mutable_during_episode discovery_or_neighbor_negotiation "
        "realized_hop_definition attempted_hop_definition over_hop_cap_action blind_hop_penalty "
        "no_free_critic_only_multihop_context unavailable_edge_does_not_remove_registered_neighbor"
    ),
    "contract.routing.path_table[]": _keys(
        "path_id source destination hops nodes"
    ),
    "contract.headroom_preflight": _keys(
        "purpose reference candidate uses_only_actor_inputs uses_fault_labels uses_future_ack "
        "uses_oracle_schedule seeds episodes_per_seed same_scenes_faults_graph_paths_and_budget "
        "task_loss_relative_improvement_min fault_recovery_auc_relative_improvement_min "
        "minimum_seed_wins maximum_total_normalized_cost_increase pass_rule on_fail"
        " ewma_alpha initial_link_delivery_estimate path_score path_tie_break "
        "sensor_availability_score deterministic_budget_projection"
    ),
    "contract.methods": _keys(
        "candidate actor_parameter_sharing actor_state action_heads action_head_semantics continuous_role_latent_dim "
        "hard_execution_projection central_critic_training_only critic_fault_privilege "
        "recurrence_reset deployment_claim"
    ),
    "contract.baselines": _keys(
        "required strongest_deployable_selection matched_parameter_rule same_decoder_and_task_head "
        "actual_costs_not_forced_equal cost_budgets_identical oracle_baseline fault_label_baseline"
        " local_only_rule all_active_rule fixed_static_rule causal_ewma_rule no_role_rule"
    ),
    "contract.training": _keys(
        "algorithm actor_input_contract critic_input_contract optimizer learning_rate "
        "gradient_clip_norm rollout_steps updates minibatches epochs_per_update discount gae_lambda "
        "entropy_coefficient checkpoint_selection no_hyperparameter_sweep no_seed_extension "
        "held_out_test_consulted"
    ),
    "contract.schedules": _keys(
        "formal_seeds training_episode_ids validation_episode_ids test_episode_ids independent_unit "
        "paired_unit matched_across_all_methods_and_baselines scene_schedule_hash_required "
        "fault_schedule_hash_required route_table_hash_required policy_rng_separate_from_environment_rng "
        "reset_hidden_and_mailbox_at_episode_boundary schedule_regeneration_after_result"
    ),
    "contract.cost_model": _keys(
        "source charged_components tx_counts_every_attempt_header_and_payload "
        "rx_counts_delivered_bytes_per_receiver listen_counts_actual_radio_on_time "
        "retry_is_diagnostic_not_duplicate_energy latency_is_end_to_end_decision_latency "
        "compute_counts_executed_tiers_only sense_counts_executed_samples_only "
        "switch_counts_executed_role_l1_change no_blind_hop_penalty raw_units_retained "
        "provisional_energy_conversion_paper_eligible lagrangian budget_freeze"
    ),
    "contract.cost_model.lagrangian": _keys(
        "reward independent_cost_critics lambda_learning_rate lambda_min lambda_max "
        "normalization_only_inside_optimizer"
    ),
    "contract.cost_model.budget_freeze": _keys(
        "source tight_multiplier medium_multiplier loose_multiplier "
        "exact_raw_budget_manifest_hash_required_before_rollout"
    ),
    "contract.metrics": _keys("task recovery cost task_recovery_tradeoff"),
    "contract.metrics.task": _keys("primary secondary direction aggregation"),
    "contract.metrics.recovery": _keys(
        "primary secondary direction no_fault_pairing"
    ),
    "contract.metrics.cost": _keys(
        "raw_components report_by_hop budget_violation_rate energy_label"
    ),
    "contract.metrics.task_recovery_tradeoff": _keys(
        "primary pareto_dominance_requires_same_evidence_class scalarized_post_hoc_ranking"
    ),
    "contract.statistics": _keys(
        "formal_seed_count seeds_are_not_independent_real_data_units paired_by "
        "paired_bootstrap_unit bootstrap_repetitions confidence_interval "
        "minimum_direction_consistent_seeds primary_ci_must_exclude_zero multiple_primary_gates "
        "no_lucky_seed_extension no_metric_threshold_or_exclusion_change_after_outcome"
    ),
    "contract.gates": _keys(
        "prerequisite reference task_loss_relative_improvement_min "
        "recovery_auc_relative_improvement_min minimum_seed_wins persistent_tail_loss_ratio_max "
        "budget_violation_rate_max task_and_recovery_paired_ci_exclude_zero pass_rule "
        "no_cross_budget_cherry_pick on_pass on_fail"
    ),
    "contract.stop_kill": _keys(
        "kill_if stop_after failed_run_retained retry_after_started_formal_attempt "
        "threshold_or_metric_tuning_after_result hardware_escalation_from_design"
    ),
    "contract.retention": _keys(
        "output_root output_must_not_exist_for_design_acceptance future_create_once retain "
        "never_retain_as_primary_evidence"
    ),
    "contract.claims": _keys("allowlist denylist"),
}


class _StrictLoader(yaml.SafeLoader):
    def compose_node(self, parent: Any, index: Any) -> Any:
        if self.check_event(AliasEvent):
            raise ValueError("YAML aliases are forbidden in the experiment contract")
        return super().compose_node(parent, index)


def _construct_unique_mapping(
    loader: _StrictLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    output: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in output:
            raise ValueError(f"duplicate YAML key: {key!r}")
        output[key] = loader.construct_object(value_node, deep=deep)
    return output


_StrictLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _exact_schema(value: Any, path: str = "contract") -> None:
    if isinstance(value, Mapping):
        expected = EXACT_MAPPING_KEYS.get(path)
        if expected is None:
            raise ValueError(f"{path} is an unregistered nested mapping")
        actual = set(value)
        if actual != expected:
            raise ValueError(
                f"{path} has unexpected keys; "
                f"missing={sorted(expected - actual)}, extra={sorted(actual - expected)}"
            )
        for key, child in value.items():
            _exact_schema(child, f"{path}.{key}")
    elif _is_sequence(value):
        for child in value:
            if isinstance(child, Mapping):
                _exact_schema(child, f"{path}[]")


def _canonical_sha(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def derive_stream_seed(
    contract_id: str, phase: str, seed: int, episode_id: int, stream: str
) -> int:
    """Reference for the frozen keyed-stream byte contract; it draws no random values."""

    if contract_id != "g2b_actor_observable_persistent_fault_v1":
        raise ValueError("unknown contract_id")
    domain = {"preflight": (PREFLIGHT_SEEDS, 31), "formal": (FORMAL_SEEDS, 639)}
    if phase not in domain or seed not in domain[phase][0] or not 0 <= episode_id <= domain[phase][1]:
        raise ValueError("phase, seed, or episode_id outside the frozen schedule")
    if stream not in ("scene", "noise", "mask", "fault", "link", "policy"):
        raise ValueError("unknown RNG stream")
    payload = (
        contract_id.encode("utf-8") + b"\0" + struct.pack("<QQ", seed, episode_id)
        + b"\0" + stream.encode("ascii")
    )
    return int.from_bytes(sha256(payload).digest()[:8], "little")


def reference_motion_step(x: float, y: float, heading: float, innovation: float) -> tuple[float, float, float]:
    """One frozen float64-equivalent motion update with repeated specular reflection."""

    theta = (0.95 * heading + 0.05 * innovation + math.pi) % (2.0 * math.pi) - math.pi
    dx, dy = 0.0125 * math.cos(theta), 0.0125 * math.sin(theta)

    def reflect(position: float, velocity: float) -> tuple[float, float]:
        phase = position + velocity
        folded = phase % 2.0
        return (folded, velocity) if folded <= 1.0 else (2.0 - folded, -velocity)

    x, dx = reflect(x, dx)
    y, dy = reflect(y, dy)
    return x, y, (math.atan2(dy, dx) + math.pi) % (2.0 * math.pi) - math.pi


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_g2b_contract(contract: Mapping[str, Any]) -> None:
    """Reject schema drift, leakage, unfair schedules, and design/execution collapse."""

    _exact_schema(contract)
    execution = contract["execution"]
    _require(execution["mode"] == "design_only", "execution mode must be design_only")
    for key in (
        "execute_authorized",
        "ready_to_execute",
        "simulator_executed",
        "training_executed",
        "hardware_executed",
    ):
        _require(execution[key] is False, f"{key} must remain false")
    _require(
        execution["approval_artifact"] is None and execution["result_artifact"] is None,
        "design-only execution cannot bind approval or result artifacts",
    )
    _require(
        execution["forbidden_entrypoints"] == FORBIDDEN_ENTRYPOINTS,
        "forbidden entrypoints must cover all data, execution, write, hardware, and network paths",
    )

    topology = contract["topology"]
    _require(topology["node_ids"] == NODE_IDS, "static topology must contain nodes 0..4")
    _require(topology["edges"] == EDGES, "static topology edge set changed")
    _require(
        topology["mode"] == "one_preregistered_static_policy_graph"
        and topology["graph_semantics"] == "deployment_assumption_not_physical_evidence"
        and topology["policy_graph_mutable"] is False
        and topology["dynamic_edge_addition_or_removal"] == "forbidden"
        and topology["topology_is_search_axis"] is False,
        "static policy graph is a deployment assumption, not physical evidence or a search axis",
    )
    _require(
        topology["neighbor_reselection_on_fault"] is False
        and topology["fixed_neighbor_table"] is True
        and topology["registered_edges_remain_during_fault"] is True,
        "neighbor table must remain fixed during faults",
    )
    _require(
        topology["edge_direction"] == "bidirectional",
        "edge direction must remain bidirectional",
    )
    _require(
        topology["same_graph_all_methods_seeds_and_budgets"] is True,
        "same graph is required across methods, seeds, and budgets",
    )
    graph_value = {
        "node_ids": topology["node_ids"],
        "edges": topology["edges"],
        "edge_direction": topology["edge_direction"],
    }
    _require(
        topology["graph_sha256"] == _canonical_sha(graph_value),
        "static graph SHA-256 mismatch",
    )

    routing = contract["routing"]
    _require(routing["allowed_hops"] == ALLOWED_HOPS, "allowed hop set must be h0..h3")
    _require(routing["blind_hop_penalty"] is None, "blind hop penalty is forbidden")
    _require(
        routing["path_rule"] == "fixed_allowlist_actor_controls_query_respond_relay_only",
        "path rule changed",
    )
    _require(routing["path_table"] == PATH_TABLE, "canonical h0..h3 path table changed")
    _require(
        routing["path_table_sha256"] == _canonical_sha(routing["path_table"]),
        "canonical path-table SHA-256 mismatch",
    )
    _require(
        routing["path_table_mutable_during_episode"] is False
        and routing["discovery_or_neighbor_negotiation"] == "forbidden"
        and routing["unavailable_edge_does_not_remove_registered_neighbor"] is True,
        "routing cannot dynamically rebuild neighbors",
    )

    observability = contract["observability"]
    _require(observability["actor_inputs"] == ACTOR_INPUTS, "actor inputs changed")
    _require(observability["critic_inputs"] == CRITIC_INPUTS, "critic inputs changed")
    _require(
        observability["actor_forbidden_inputs"] == ACTOR_FORBIDDEN,
        "forbidden actor inputs changed",
    )
    _require(
        observability["critic_forbidden_inputs"] == CRITIC_FORBIDDEN,
        "critic forbidden inputs changed",
    )
    _require(
        observability["fault_labels_used_for_optimization"] is False,
        "fault labels cannot be used for optimization",
    )

    workload = contract["workload"]
    _require(
        _canonical_sha(workload["generator"])
        == "33568d4c1144a7eb1622c93c243e1e7438a5b85b2f73a90ccbc0c66cb2d89c59",
        "generator, event, or noise parameters changed",
    )
    _require(
        workload["sealed_namespaces"] == ["S3", "S4"]
        and workload["s3_access"] == "forbidden"
        and workload["s4_access"] == "forbidden",
        "S3/S4 must remain sealed and forbidden",
    )
    faults = contract["faults"]
    _require(
        faults["matched_fault_schedule_hash_required"] is True,
        "matched fault schedule hash is required",
    )
    _require(
        _canonical_sha(faults)
        == "92e5899a8117d5155b7867cab638a100b48660cf422929c343626d9b54f2d277",
        "fault severity or link probabilities changed",
    )
    _require(
        faults["fault_process_hidden_from_actor_and_critic"] is True
        and faults["graph_and_neighbor_table_change_on_fault"] is False,
        "fault process must be hidden without changing graph or neighbors",
    )

    headroom = contract["headroom_preflight"]
    _require(
        headroom["candidate"] == "causal_ack_mask_ewma"
        and headroom["uses_only_actor_inputs"] is True
        and headroom["uses_fault_labels"] is False
        and headroom["uses_future_ack"] is False
        and headroom["uses_oracle_schedule"] is False
        and headroom["seeds"] == PREFLIGHT_SEEDS,
        "headroom preflight must be causal, actor-legal, and non-oracle",
    )
    _require(
        headroom["same_scenes_faults_graph_paths_and_budget"] is True,
        "headroom matched scenes, faults, graph, paths, and budget are required",
    )
    _require(headroom["pass_rule"] == "all_conjuncts", "headroom pass rule must be AND")

    _require(contract["methods"]["action_heads"] == ACTIONS, "action heads changed")
    _require(
        _canonical_sha(contract["baselines"])
        == "872f7506b58f7c02af5b9fbdcae516f26fad8b483f0abe2c0d3db9160dfdab28",
        "baseline definitions changed",
    )

    schedules = contract["schedules"]
    _require(schedules["formal_seeds"] == FORMAL_SEEDS, "formal seeds changed")
    _require(
        schedules["matched_across_all_methods_and_baselines"] is True
        and schedules["scene_schedule_hash_required"] is True
        and schedules["fault_schedule_hash_required"] is True
        and schedules["route_table_hash_required"] is True,
        "matched schedules and hashes are required",
    )

    cost = contract["cost_model"]
    _require(cost["charged_components"] == COST_COMPONENTS, "charged components changed")
    _require(
        cost["tx_counts_every_attempt_header_and_payload"] is True
        and cost["rx_counts_delivered_bytes_per_receiver"] is True
        and cost["listen_counts_actual_radio_on_time"] is True
        and cost["compute_counts_executed_tiers_only"] is True
        and cost["sense_counts_executed_samples_only"] is True
        and cost["switch_counts_executed_role_l1_change"] is True,
        "realized cost accounting must remain complete",
    )
    _require(
        cost["retry_is_diagnostic_not_duplicate_energy"] is True
        and cost["no_blind_hop_penalty"] is True,
        "retry cannot duplicate energy and blind hop penalties are forbidden",
    )
    _require(
        cost["latency_is_end_to_end_decision_latency"] is True
        and cost["raw_units_retained"] is True
        and cost["provisional_energy_conversion_paper_eligible"] is False
        and cost["lagrangian"]["independent_cost_critics"] is True
        and cost["lagrangian"]["normalization_only_inside_optimizer"] is True
        and cost["budget_freeze"]["exact_raw_budget_manifest_hash_required_before_rollout"] is True,
        "latency and complete cost booleans must remain frozen",
    )

    _require(
        _canonical_sha(contract["metrics"])
        == "d884d6eec1095d6d5e7ac26cfc6ee11e67a2345f8970082d493d15745701bf93",
        "task, recovery, or cost metrics changed",
    )
    _require(
        contract["gates"]["pass_rule"] == "all_conjuncts_at_one_preregistered_budget",
        "formal pass rule must be AND at one preregistered budget",
    )

    kills = contract["stop_kill"]["kill_if"]
    _require(kills == KILL_CRITERIA, "complete stop/kill including headroom kill criteria changed")
    claims = contract["claims"]
    _require(claims["allowlist"] == CLAIM_ALLOWLIST, "claim allowlist changed")
    _require(claims["denylist"] == CLAIM_DENYLIST, "claim denylist changed")
    for section, expected_sha in SECTION_SHA256.items():
        _require(
            _canonical_sha(contract[section]) == expected_sha,
            f"{section.replace('_', '/')} frozen section changed",
        )
    _require(contract["paper_eligible"] is False, "design cannot be paper eligible")
    _require(
        _canonical_sha(contract) == EXPECTED_SEMANTIC_SHA256,
        "contract semantic SHA-256 mismatch",
    )


def load_g2b_contract(
    path: Path = CONTRACT_PATH,
    *,
    require_canonical_path: bool = True,
    require_expected_sha: bool = True,
) -> dict[str, Any]:
    """Load and validate without reading data, creating outputs, or executing a run."""

    resolved = path.resolve()
    if require_canonical_path and resolved != CONTRACT_PATH.resolve():
        raise ValueError("contract must use the canonical contract path")
    raw = resolved.read_bytes()
    raw_sha = sha256(raw).hexdigest()
    if require_expected_sha and raw_sha != EXPECTED_CONTRACT_SHA256:
        raise ValueError("contract raw SHA-256 mismatch")
    document = yaml.load(raw.decode("utf-8"), Loader=_StrictLoader)
    if not isinstance(document, Mapping):
        raise ValueError("contract document must be a mapping")
    contract = dict(document)
    validate_g2b_contract(contract)
    return {
        "schema": contract["schema"],
        "contract_id": contract["contract_id"],
        "contract_sha256": raw_sha,
        "semantic_sha256": _canonical_sha(contract),
        "execute_authorized": contract["execution"]["execute_authorized"],
        "ready_to_execute": contract["execution"]["ready_to_execute"],
        "paper_eligible": contract["paper_eligible"],
        "node_ids": list(contract["topology"]["node_ids"]),
        "allowed_hops": list(contract["routing"]["allowed_hops"]),
        "formal_seeds": list(contract["schedules"]["formal_seeds"]),
        "s3_access": contract["workload"]["s3_access"],
        "s4_access": contract["workload"]["s4_access"],
        "contract": contract,
    }
