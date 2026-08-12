"""Exact nested shape for the frozen multistage experiment design."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def _keys(names: str) -> frozenset[str]:
    return frozenset(names.split())


EXACT_MAPPING_KEYS = {
    "contract": _keys(
        "schema schema_version contract_id status classification paper_eligible execution scope "
        "route_evaluation entry_gate hypotheses datasets topology runtime_actions routing nas "
        "pretraining transfer_comparison promotion g3_matrix baselines cost_model metrics "
        "statistics resource_evidence kill_criteria retention claims"
    ),
    "contract.execution": _keys(
        "mode execute_authorized ready_to_execute approval_artifact result_artifact nas_executed "
        "data_pretraining_executed marl_executed hardware_executed forbidden_entrypoints"
    ),
    "contract.scope": _keys(
        "primary_domain deployment_anchors topology_anchor sequence "
        "preserves_current_g2_contract_byte_for_byte modifies_ota_or_wired_or_deployable_paths "
        "historical_negative_routes_rerun"
    ),
    "contract.route_evaluation": _keys("closest_work_snapshot routes"),
    "contract.route_evaluation.routes[]": _keys(
        "rank id disposition one_sentence_story hypothesis falsifier decisive_probe resource_fit "
        "negative_value"
    ),
    "contract.entry_gate": _keys("pre_g2 parent_gate post_g2 s3_access s4_access"),
    "contract.entry_gate.pre_g2": _keys(
        "allowed_stages allowed_datasets required_separate_child_approval opportunity_access "
        "marl_or_result_claim task_selector_or_role_policy_training"
    ),
    "contract.entry_gate.parent_gate": _keys(
        "required_predecessor required_terminal_decision required_claim on_pass on_failure "
        "g2_data_reuse_for_rescue"
    ),
    "contract.entry_gate.post_g2": _keys(
        "allowed_stages opportunity_access marl_access"
    ),
    "contract.hypotheses": _keys(
        "primary architecture_falsifier transfer_falsifier marl_falsifier mechanism_test"
    ),
    "contract.datasets[]": _keys(
        "id role node_semantics source_binding group_unit allowed_train_design "
        "forbidden_namespaces split_groups_pairwise_disjoint split_manifest_hash_required "
        "window_cross_group reset_at_group_boundary normalization adapter"
    ),
    "contract.datasets[].normalization": _keys(
        "method fit_scope statistics_shared_across_datasets missing_value"
    ),
    "contract.datasets[].adapter": _keys(
        "ownership input_channels_per_node output_width_matches_shared_core"
    ),
    "contract.topology": _keys(
        "mode physical_topology_mutable topology_is_search_axis dynamic_edge_addition_or_removal "
        "graph_hash_required_before_experiment_access graph_hash_must_match_approved_child "
        "same_graph_for_all_methods_seeds_budgets_within_experiment graph_suite "
        "physical_opportunity_radio_claim cross_dataset_topology_transfer_claim"
    ),
    "contract.topology.graph_suite[]": _keys(
        "experiment_scope dataset_id graph_semantics graph_sha256 hash_state"
    ),
    "contract.runtime_actions": _keys(
        "dynamic_actions forbidden_dynamic_actions slow_role hard_projection_required "
        "policy_action_and_executed_action_both_logged"
    ),
    "contract.runtime_actions.slow_role": _keys(
        "role_latent_dim role_epoch_steps minimum_hold_role_epochs emergency_update"
    ),
    "contract.routing": _keys(
        "allowed_hops hop_zero_semantics path_rule realized_hop_definition "
        "attempted_hop_definition over_hop_cap_action hop_count_penalty "
        "hop_is_reporting_stratum_not_objective no_free_critic_only_multihop_context"
    ),
    "contract.nas": _keys(
        "search_type topology_is_search_axis families parameter_tiers "
        "one_candidate_per_family_tier candidate_grid_size exact_parameter_count_required "
        "dataset_adapter_parameters_reported_separately shared_core_parameters_identical_across_datasets "
        "architecture_seed search_budget exact_g_class_control_included transformer_or_large_expert_family"
    ),
    "contract.nas.families[]": _keys("id block"),
    "contract.nas.parameter_tiers[]": _keys(
        "id minimum_shared_parameters maximum_shared_parameters"
    ),
    "contract.nas.search_budget": _keys(
        "structural_candidates pretraining_seeds_per_candidate self_supervised_epochs "
        "supervised_epochs early_stopping"
    ),
    "contract.pretraining": _keys(
        "pre_g2_allowed_datasets opportunity_access_before_g2 "
        "marl_or_role_policy_optimization_before_g2 shared_components "
        "dataset_specific_components self_supervised_objectives "
        "pre_g2_anchor_supervised_objectives post_g2_opportunity_objectives "
        "dataset_batch_policy optimizer learning_rate weight_decay gradient_clip_norm dtype "
        "checkpoint_selection selection_never_reads_outer_held_or_sealed_test "
        "parent_lineage_and_adapter_hashes_required"
    ),
    "contract.transfer_comparison": _keys(
        "regimes scratch pretrained_frozen pretrained_finetune matched_total_update_budget "
        "matched_optimizer_and_batch_schedule no_extra_finetune_epochs "
        "report_negative_transfer_per_dataset_and_group"
    ),
    "contract.promotion": _keys(
        "prerequisite_filters pareto_axes dominance_requires_comparable_evidence_class "
        "provisional_energy_is_not_pareto_axis measured_energy_is_not_available "
        "maximum_marl_candidates at_most_one_per_family_before_fill overflow_rule "
        "no_validation_or_test_tiebreak empty_pareto_action"
    ),
    "contract.promotion.pareto_axes": _keys("maximize minimize"),
    "contract.g3_matrix": _keys(
        "n4_screen formal_seeds budget_points core_methods transfer_ablation_method "
        "transfer_ablation_budget transfer_ablation_regimes maximum_formal_training_runs "
        "same_windows_faults_topology_and_protocol deterministic_hard_policy_evaluation "
        "task_off_nodes_in_system_metric strongest_deployable_baseline_selected_without_test"
    ),
    "contract.g3_matrix.n4_screen": _keys(
        "candidates transfer_regimes seeds budget_point maximum_training_runs selection_rule claim_scope"
    ),
    "contract.baselines": _keys("information selector system parameter_matching"),
    "contract.baselines.parameter_matching": _keys(
        "no_role_extra_hidden_or_mlp discrete_and_continuous_parameter_delta_reported "
        "separate_encoder_fleet_and_per_node_flash_reported"
    ),
    "contract.cost_model": _keys(
        "source_stage_at_design charged_components tx_byte_hop_includes_headers_and_all_attempts "
        "rx_byte_hop_counts_delivered_frame_bytes_per_receiver retry_cost_not_double_counted "
        "listen_cost_uses_actual_radio_on_time compute_cost_uses_executed_tiers_not_requested_gates "
        "switch_cost_uses_executed_role_change no_blind_hop_penalty lagrangian budget_freeze deadline"
    ),
    "contract.cost_model.retry_cost_not_double_counted": _keys(
        "tx_energy_uses_attempt_bytes retry_attempt_is_separate_protocol_constraint_and_diagnostic"
    ),
    "contract.cost_model.lagrangian": _keys(
        "reward independent_cost_critics update lambda_learning_rate lambda_min lambda_max "
        "raw_units_retained_for_reporting normalization_only_inside_optimizer"
    ),
    "contract.cost_model.budget_freeze": _keys(
        "source formulas infeasible_if_oracle_cannot_improve_within_budget "
        "child_budget_manifest_hash_required_before_n4"
    ),
    "contract.cost_model.budget_freeze.formulas": _keys("tight medium loose"),
    "contract.cost_model.deadline": _keys(
        "actor_compute_p95_ms_strictly_less_than application_decision_deadline_ms "
        "violation_probability_max"
    ),
    "contract.metrics": _keys(
        "primary_task primary_g3_alternatives collaboration routing role recovery constraint system"
    ),
    "contract.metrics.primary_task": _keys(
        "optional_mode required_mode direction_optional direction_required"
    ),
    "contract.metrics.primary_g3_alternatives": _keys(
        "task_relative_improvement_min same_quality_cost_reduction_min "
        "recovery_auc_relative_improvement_min"
    ),
    "contract.statistics": _keys(
        "formal_seed_count independent_units seeds_are_not_independent_data_units paired_by "
        "paired_bootstrap_ci bootstrap_unit minimum_direction_consistent_seeds "
        "g3_ci_must_exclude_zero no_lucky_seed_extension "
        "no_metric_or_threshold_change_after_outcome sealed_test_consulted"
    ),
    "contract.resource_evidence": _keys(
        "quality flash whole_static_sram activation scratch stack runtime provisional_energy "
        "measured_energy combined_peak_sram"
    ),
    "contract.resource_evidence.quality": _keys("definition aggregation evidence_class"),
    "contract.resource_evidence.flash": _keys(
        "definition aggregation release_limit_bytes evidence_class"
    ),
    "contract.resource_evidence.whole_static_sram": _keys(
        "definition aggregation evidence_class"
    ),
    "contract.resource_evidence.activation": _keys("definition aggregation evidence_class"),
    "contract.resource_evidence.scratch": _keys("definition aggregation evidence_class"),
    "contract.resource_evidence.stack": _keys(
        "definition aggregation unavailable_value evidence_class"
    ),
    "contract.resource_evidence.runtime": _keys(
        "definition aggregation compute_and_end_to_end_separate "
        "host_or_model_estimate_is_provisional evidence_class"
    ),
    "contract.resource_evidence.provisional_energy": _keys(
        "definition aggregation pareto_eligible paper_eligible evidence_class"
    ),
    "contract.resource_evidence.measured_energy": _keys(
        "definition aggregation available_at_design value pareto_eligible_only_after_g6 evidence_class"
    ),
    "contract.resource_evidence.combined_peak_sram": _keys("value reason"),
    "contract.kill_criteria": _keys(
        "before_nas during_nas during_pretraining before_opportunity_transfer before_marl "
        "during_g3 failure_action"
    ),
    "contract.retention": _keys(
        "output_root output_must_not_exist_for_design_acceptance future_create_once retain "
        "never_retain_as_primary_evidence"
    ),
    "contract.claims": _keys("allowlist denylist"),
}


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def validate_exact_nested_schema(value: Any, path: str = "contract") -> None:
    """Reject every unknown/missing mapping key, including list-item mappings."""

    if isinstance(value, Mapping):
        expected = EXACT_MAPPING_KEYS.get(path)
        if expected is None:
            raise ValueError(f"{path} is an unregistered nested mapping")
        actual = set(value)
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise ValueError(
                f"{path} has unexpected keys; missing={missing}, extra={extra}"
            )
        for key, child in value.items():
            validate_exact_nested_schema(child, f"{path}.{key}")
        return
    if _is_sequence(value):
        for child in value:
            validate_exact_nested_schema(child, f"{path}[]")


__all__ = ["EXACT_MAPPING_KEYS", "validate_exact_nested_schema"]
