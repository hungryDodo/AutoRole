"""Frozen, data-free contract for N1 cross-dataset shared-core pretraining."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from autorole.experiment.multistage_n0_structure_registry import (
    EXPECTED_N0_CONFIG_RAW_SHA256,
    EXPECTED_N0_CONFIG_SEMANTIC_SHA256,
    build_n0_structure_registry,
)
from autorole.experiment.multistage_nas_marl_contract import (
    EXPECTED_SEMANTIC_SHA256,
    load_multistage_contract,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = PROJECT_ROOT / "configs" / "experiments" / "n1_anchor_pretraining_contract_v1.json"
EXPECTED_CONFIG_RAW_SHA256 = "bc079352f0bf66fdb95bdb5cfdacca5d554c8dd246d092d6b7bf79fd0964f08d"
EXPECTED_CONFIG_SEMANTIC_SHA256 = "2afa005885d40cda422dfb070e27c67b99fbd1dc66de172f38dcb90f588795bb"

ANCHOR_IDS = ("uci_hydraulic_ps1", "indoor_fire", "intel_lab")
N0_ROSTER = (
    ("gru_mlp_micro", 8019), ("gru_mlp_small", 47547),
    ("gru_mlp_base", 119067), ("gru_mlp_large", 224259),
    ("tcn_gru_micro", 9203), ("tcn_gru_small", 44307),
    ("tcn_gru_base", 119907), ("tcn_gru_large", 233723),
    ("set_message_gru_micro", 6059), ("set_message_gru_small", 39163),
    ("set_message_gru_base", 116003), ("set_message_gru_large", 233547),
)
EXPECTED_ANCHORS = (
    (
        "uci_hydraulic_ps1", "uci_anchor_pretraining",
        "registered_seeded_static_virtual_policy_graph_not_physical_or_native_geometry",
        "uci_ps1_to_ps6_six_native_pressure_adapter",
        "pending_outer_fold_train_only_q7_aware_normalization_child",
        "uci_reconstruction_head", "uci_ps1_reconstruction_target_mapping",
        "acquisition_cycle_block",
    ),
    (
        "indoor_fire", "indoor_anchor_pretraining",
        "registered_seeded_static_virtual_policy_graph_not_physical_or_native_geometry",
        "indoor_fire_native_sensor_adapter",
        "pending_outer_fold_train_only_q7_aware_normalization_child",
        "indoor_event_head", "indoor_fire_event_label_mapping", "experiment_group",
    ),
    (
        "intel_lab", "intel_anchor_pretraining", "registered_static_coordinate_graph",
        "intel_lab_mote_channel_adapter",
        "pending_outer_fold_train_only_q7_aware_normalization_child",
        "intel_graph_context_head", "intel_lab_graph_context_mapping",
        "chronological_source_block",
    ),
)


def _exact(value: Any, expected: frozenset[str], name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != expected:
        actual = set(value) if isinstance(value, Mapping) else set()
        raise ValueError(
            f"{name} has unexpected keys; missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
    return value


def _sequence(value: Any, name: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a sequence")
    return value


def _integer(value: Any, name: str, *, positive: bool = False) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or (positive and value <= 0):
        qualifier = "positive integer" if positive else "integer"
        raise ValueError(f"{name} must be a {qualifier}")
    return value


def _number(value: Any, name: str, *, positive: bool = False) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if positive and result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _canonical_sha(value: Mapping[str, Any]) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in pairs:
        if key in output:
            raise ValueError(f"duplicate JSON key: {key!r}")
        output[key] = value
    return output


def _validate_anchor(anchor: Any, expected: tuple[str, ...], index: int) -> None:
    item = _exact(anchor, frozenset({
        "dataset_id", "static_graph", "dataset_specific", "group_unit",
        "allowed_design_namespaces", "forbidden_namespaces", "manifest_status",
    }), f"anchors[{index}]")
    dataset, scope, semantics, adapter, normalization, head, labels, group = expected
    graph = _exact(item["static_graph"], frozenset({
        "experiment_scope", "graph_semantics", "graph_identity", "graph_sha256", "hash_state",
    }), f"anchors[{index}].static_graph")
    if (
        item["dataset_id"], graph["experiment_scope"], graph["graph_semantics"],
        graph["graph_identity"], graph["graph_sha256"], graph["hash_state"],
    ) != (
        dataset, scope, semantics, f"{scope}:{dataset}:{semantics}", None,
        "required_in_approved_child_before_data_access",
    ):
        raise ValueError("anchor static graph identity or binding changed")
    specific = _exact(item["dataset_specific"], frozenset({
        "raw_adapter", "normalization", "task_head", "label_mapping",
    }), f"anchors[{index}].dataset_specific")
    if (
        specific["raw_adapter"], specific["normalization"], specific["task_head"],
        specific["label_mapping"], item["group_unit"],
    ) != (adapter, normalization, head, labels, group):
        raise ValueError("dataset-specific adapter, normalization, head, or labels changed")
    if (
        list(_sequence(item["allowed_design_namespaces"], "allowed design namespaces"))
        != ["train", "validation"]
        or list(_sequence(item["forbidden_namespaces"], "forbidden namespaces")) != ["test"]
        or item["manifest_status"]
        != "source_split_graph_and_normalization_manifests_pending_approved_child"
    ):
        raise ValueError("anchor split namespaces changed")


def _validate_config_document(value: Any) -> dict[str, Any]:
    config = _exact(value, frozenset({
        "schema", "schema_version", "contract_id", "status", "execution", "source_pins",
        "anchors", "model_boundary", "objectives", "comparison", "split_and_provenance",
        "optimization_budget", "implementation_blockers", "evaluation", "kill_criteria", "claims",
    }), "N1 config")
    if (
        _integer(config["schema_version"], "schema_version") != 1
        or config["schema"] != "autorole.n1-anchor-pretraining.contract"
        or config["contract_id"] != "autorole_n1_anchor_pretraining_contract_v1"
        or config["status"] != "frozen_design_not_executed"
    ):
        raise ValueError("N1 config identity changed")
    execution = _exact(config["execution"], frozenset({
        "mode", "execute_authorized", "ready_to_execute", "data_access", "training", "output_root",
    }), "execution")
    if (
        execution["mode"] != "design_only_no_data_io"
        or execution["execute_authorized"] is not False
        or execution["ready_to_execute"] is not False
        or execution["data_access"] != "forbidden_pending_approved_child"
        or execution["training"] != "forbidden_pending_approved_child"
        or execution["output_root"] is not None
    ):
        raise ValueError("N1 execution must remain data-free and non-executable")
    pins = _exact(config["source_pins"], frozenset({
        "multistage_contract_id", "multistage_semantic_sha256",
        "n0_registry_config_raw_sha256", "n0_registry_config_semantic_sha256",
    }), "source_pins")
    if dict(pins) != {
        "multistage_contract_id": "autorole_multistage_nas_crossdata_marl_design_v1",
        "multistage_semantic_sha256": EXPECTED_SEMANTIC_SHA256,
        "n0_registry_config_raw_sha256": EXPECTED_N0_CONFIG_RAW_SHA256,
        "n0_registry_config_semantic_sha256": EXPECTED_N0_CONFIG_SEMANTIC_SHA256,
    }:
        raise ValueError("N1 external source pins changed")
    anchors = _sequence(config["anchors"], "anchors")
    if len(anchors) != 3:
        raise ValueError("N1 must retain exactly three anchors")
    for index, expected in enumerate(EXPECTED_ANCHORS):
        _validate_anchor(anchors[index], expected, index)
    boundary = _exact(config["model_boundary"], frozenset({
        "shared_components", "dataset_specific_components", "n0_candidate_ids",
        "shared_parameter_count_source", "topology_search",
    }), "model_boundary")
    if (
        list(_sequence(boundary["shared_components"], "shared components"))
        != ["sensor_encoder_core", "mailbox_encoder", "recurrent_state", "message_core"]
        or list(_sequence(boundary["dataset_specific_components"], "dataset-specific components"))
        != ["raw_adapter", "normalization", "task_head", "label_mapping"]
        or list(_sequence(boundary["n0_candidate_ids"], "N0 candidate IDs"))
        != [row[0] for row in N0_ROSTER]
        or boundary["shared_parameter_count_source"] != "n0_exact_closed_form_shared_core_v1"
        or boundary["topology_search"] != "forbidden"
    ):
        raise ValueError("N1 shared-core boundary or exact N0 roster changed")
    objectives = _exact(config["objectives"], frozenset({
        "causal_self_supervised", "anchor_supervised", "dataset_sampling", "causal_context",
    }), "objectives")
    if (
        list(_sequence(objectives["causal_self_supervised"], "causal objectives"))
        != ["masked_local_reconstruction", "causal_next_step_prediction", "received_context_recovery"]
        or list(_sequence(objectives["anchor_supervised"], "anchor objectives"))
        != ["uci_reconstruction_head", "indoor_event_head", "intel_graph_context_head"]
        or objectives["dataset_sampling"] != "equal_dataset_probability_then_group_balanced_sampling"
        or objectives["causal_context"] != "received_context_only_from_prior_delivered_messages"
    ):
        raise ValueError("N1 objectives or causal context changed")
    comparison = _exact(config["comparison"], frozenset({
        "regimes", "scratch", "pretrained_frozen", "pretrained_finetune",
        "matched_total_update_budget", "matched_parameter_budget",
        "matched_optimizer_and_batch_schedule", "no_extra_finetune_epochs",
    }), "comparison")
    if (
        list(_sequence(comparison["regimes"], "comparison regimes"))
        != ["scratch", "pretrained_frozen", "pretrained_finetune"]
        or comparison["scratch"] != "random_shared_core_same_initialization_seed_table"
        or comparison["pretrained_frozen"] != "freeze_shared_core_train_only_dataset_specific_components"
        or comparison["pretrained_finetune"] != "unfreeze_shared_core_after_two_adapter_head_warmup_epochs"
        or comparison["matched_total_update_budget"] is not True
        or comparison["matched_parameter_budget"] != "same_n0_shared_core_and_dataset_specific_component_template_per_target"
        or comparison["matched_optimizer_and_batch_schedule"] is not True
        or comparison["no_extra_finetune_epochs"] is not True
    ):
        raise ValueError("N1 matched transfer comparison changed")
    splits = _exact(config["split_and_provenance"], frozenset({
        "groups_pairwise_disjoint", "window_cross_group", "reset_at_group_boundary",
        "normalization_fit_scope", "normalization_statistics_shared_across_datasets",
        "source_and_split_manifests", "outer_held_or_test_read_for_selection",
    }), "split_and_provenance")
    if (
        splits["groups_pairwise_disjoint"] is not True
        or splits["window_cross_group"] != "forbidden"
        or splits["reset_at_group_boundary"] is not True
        or splits["normalization_fit_scope"] != "outer_fold_train_groups_only"
        or splits["normalization_statistics_shared_across_datasets"] is not False
        or splits["source_and_split_manifests"] != "pending_approved_child_before_data_access"
        or splits["outer_held_or_test_read_for_selection"] != "forbidden"
    ):
        raise ValueError("N1 split, normalization, or manifest safety changed")
    budget = _exact(config["optimization_budget"], frozenset({
        "pretraining_seeds", "self_supervised_epochs", "anchor_supervised_epochs", "optimizer",
        "learning_rate", "weight_decay", "gradient_clip_norm", "early_stopping",
    }), "optimization_budget")
    if (
        list(_sequence(budget["pretraining_seeds"], "pretraining seeds")) != [31, 47]
        or any(_integer(seed, "pretraining seed", positive=True) not in {31, 47} for seed in budget["pretraining_seeds"])
        or _integer(budget["self_supervised_epochs"], "self-supervised epochs", positive=True) != 12
        or _integer(budget["anchor_supervised_epochs"], "anchor-supervised epochs", positive=True) != 8
        or budget["optimizer"] != "adamw"
        or _number(budget["learning_rate"], "learning rate", positive=True) != 0.0003
        or _number(budget["weight_decay"], "weight decay", positive=True) != 0.0001
        or _number(budget["gradient_clip_norm"], "gradient clip norm", positive=True) != 1.0
        or budget["early_stopping"] != "forbidden"
    ):
        raise ValueError("N1 optimization budget changed")
    blockers = _exact(config["implementation_blockers"], frozenset({
        "current_pretrain_cli", "current_checkpoint_lineage", "current_processed_normalization",
        "dataset_specific_adapters", "anchor_task_heads", "joint_runner",
        "received_context_objective", "indoor_fire_provenance", "intel_lab_provenance",
        "intel_lab_masker", "required_child_capabilities",
    }), "implementation_blockers")
    if (
        blockers["current_pretrain_cli"] != "single_dataset_default_adam_not_authorized_for_n1"
        or blockers["current_checkpoint_lineage"] != "same_data_fingerprint_and_split_only_not_cross_dataset_inheritance"
        or blockers["current_processed_normalization"] != "legacy_train_only_not_q7_aware_outer_fold_contract"
        or blockers["dataset_specific_adapters"] != "no_implemented_dataset_specific_1_5_4_dimensional_adapters"
        or blockers["anchor_task_heads"] != "no_implemented_three_dataset_specific_anchor_heads"
        or blockers["joint_runner"] != "no_joint_three_dataset_group_balanced_adamw_runner"
        or blockers["received_context_objective"] != "not_implemented_current_same_time_ground_truth_aggregation_is_invalid"
        or blockers["indoor_fire_provenance"] != "missing_groups_by_time_and_full_window_binding_not_paper_eligible"
        or blockers["intel_lab_provenance"] != "missing_group_reset_manifest"
        or blockers["intel_lab_masker"] != "full_temporal_block_masker_is_computationally_unsuitable_requires_streaming_optimization"
        or list(_sequence(blockers["required_child_capabilities"], "required child capabilities"))
        != [
            "dataset_specific_1_5_4_dimensional_adapters",
            "three_dataset_specific_anchor_heads",
            "balanced_three_dataset_shared_core_adamw_runner",
            "causal_received_context_objective_from_prior_delivered_messages",
            "cross_dataset_parent_lineage",
            "fold_local_q7_aware_normalization_manifests",
            "indoor_groups_by_time_full_window_source_split_graph_manifests",
            "intel_group_reset_source_split_graph_manifest",
            "streaming_intel_temporal_block_masker",
        ]
    ):
        raise ValueError("N1 implementation blockers or required child capabilities changed")
    evaluation = _exact(config["evaluation"], frozenset({
        "selection_metric", "quality_metrics", "resource_metrics", "resource_quality_join",
        "report_negative_transfer_per_dataset_and_group", "metrics_fixed_before_data_access",
    }), "evaluation")
    if (
        evaluation["selection_metric"] != "earliest_best_inner_design_macro_score"
        or list(_sequence(evaluation["quality_metrics"], "quality metrics"))
        != ["masked_reconstruction_macro_rmse", "next_step_macro_rmse", "received_context_macro_rmse", "anchor_supervised_macro_score"]
        or list(_sequence(evaluation["resource_metrics"], "resource metrics"))
        != ["exact_shared_parameter_count", "linked_flash_bytes", "whole_static_sram_bytes", "activation_arena_bytes", "kernel_scratch_bytes", "full_mailbox_macs"]
        or evaluation["resource_quality_join"] != "same_exact_checkpoint_and_split_manifest_hash_required"
        or evaluation["report_negative_transfer_per_dataset_and_group"] is not True
        or evaluation["metrics_fixed_before_data_access"] is not True
    ):
        raise ValueError("N1 metrics or resource-quality join changed")
    kills = _exact(config["kill_criteria"], frozenset({
        "before_execution", "after_execution", "no_tuning_or_extra_seed_after_kill",
    }), "kill_criteria")
    if (
        list(_sequence(kills["before_execution"], "pre-execution kills"))
        != ["missing_source_or_split_manifest", "missing_static_graph_hash", "n0_roster_or_pin_mismatch", "forbidden_namespace_requested"]
        or list(_sequence(kills["after_execution"], "post-execution kills"))
        != ["nonfinite_group_metric", "lineage_or_same_checkpoint_join_missing", "all_pretrained_regimes_fail_scratch_on_all_anchor_metrics"]
        or kills["no_tuning_or_extra_seed_after_kill"] is not True
    ):
        raise ValueError("N1 stop/kill rules changed")
    claims = _exact(config["claims"], frozenset({"allowlist", "denylist"}), "claims")
    if (
        list(_sequence(claims["allowlist"], "claim allowlist")) != ["design_only_pretraining_protocol"]
        or list(_sequence(claims["denylist"], "claim denylist"))
        != ["dataset_accessed", "training_executed", "transfer_improved", "opportunity", "marl", "role_or_selector_policy", "topology_search", "hardware_or_energy_result"]
    ):
        raise ValueError("N1 claim boundary changed")
    return json.loads(json.dumps(config))


def load_n1_anchor_pretraining_config(path: Path | str = CONFIG_PATH) -> dict[str, Any]:
    """Load the canonical design artifact, never a dataset or training input."""

    resolved = Path(path).resolve()
    if resolved != CONFIG_PATH.resolve():
        raise ValueError("N1 config must use its canonical path")
    try:
        raw = resolved.read_bytes()
        document = json.loads(raw.decode("utf-8"), object_pairs_hook=_reject_duplicate_pairs)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("N1 config must be readable JSON") from exc
    if sha256(raw).hexdigest() != EXPECTED_CONFIG_RAW_SHA256:
        raise ValueError("N1 config raw SHA-256 does not match the code-side pin")
    if _canonical_sha(document) != EXPECTED_CONFIG_SEMANTIC_SHA256:
        raise ValueError("N1 config semantic SHA-256 does not match the code-side pin")
    return _validate_config_document(document)


def _validate_injected_config(config: Mapping[str, Any]) -> dict[str, Any]:
    copied = json.loads(json.dumps(config))
    if _canonical_sha(copied) != EXPECTED_CONFIG_SEMANTIC_SHA256:
        raise ValueError("injected N1 config must match the code-side semantic pin")
    return _validate_config_document(copied)


def _n0_candidates() -> list[dict[str, Any]]:
    registry = build_n0_structure_registry(load_multistage_contract()["contract"])
    candidates = [
        {
            "id": entry["id"], "family": entry["family"], "tier": entry["tier"],
            "shape": entry["shape"],
            "exact_shared_parameter_count": entry["exact_shared_parameter_count"],
            "static_graph_slots": entry["static_graph_slots"],
        }
        for entry in registry["entries"]
    ]
    if [(row["id"], row["exact_shared_parameter_count"]) for row in candidates] != list(N0_ROSTER):
        raise ValueError("N1 external exact N0 roster pin changed")
    return candidates


def _expected_contract(config: Mapping[str, Any]) -> dict[str, Any]:
    report = load_multistage_contract()
    if report["contract_id"] != config["source_pins"]["multistage_contract_id"]:
        raise ValueError("N1 multistage contract identity mismatch")
    if report["semantic_sha256"] != config["source_pins"]["multistage_semantic_sha256"]:
        raise ValueError("N1 multistage contract semantic pin mismatch")
    return {
        "schema": "autorole.n1-anchor-pretraining.plan",
        "schema_version": 1,
        "contract_id": config["contract_id"],
        "status": config["status"],
        "execution": config["execution"],
        "config_raw_sha256": EXPECTED_CONFIG_RAW_SHA256,
        "config_semantic_sha256": EXPECTED_CONFIG_SEMANTIC_SHA256,
        "source_pins": config["source_pins"],
        "anchors": config["anchors"],
        "model_boundary": config["model_boundary"],
        "objectives": config["objectives"],
        "comparison": config["comparison"],
        "split_and_provenance": config["split_and_provenance"],
        "optimization_budget": config["optimization_budget"],
        "implementation_blockers": config["implementation_blockers"],
        "evaluation": config["evaluation"],
        "kill_criteria": config["kill_criteria"],
        "claims": config["claims"],
        "n0_candidates": _n0_candidates(),
    }


def validate_n1_anchor_pretraining_contract(
    contract: Mapping[str, Any], *, config: Mapping[str, Any] | None = None,
) -> None:
    """Fail closed on design drift; this function performs no data or training I/O."""

    frozen = load_n1_anchor_pretraining_config() if config is None else _validate_injected_config(config)
    expected = _expected_contract(frozen)
    item = _exact(contract, frozenset(expected), "N1 contract")
    if _integer(item["schema_version"], "N1 schema_version") != 1:
        raise ValueError("N1 schema_version must be integer 1")
    if dict(item) != expected:
        raise ValueError("N1 contract semantic, N0 roster, or static graph binding changed")


def build_n1_anchor_pretraining_contract(
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the sealed N1 design, without data access, output writes, or training."""

    frozen = load_n1_anchor_pretraining_config() if config is None else _validate_injected_config(config)
    contract = _expected_contract(frozen)
    validate_n1_anchor_pretraining_contract(contract, config=frozen)
    return contract


__all__ = [
    "ANCHOR_IDS", "CONFIG_PATH", "EXPECTED_CONFIG_RAW_SHA256", "EXPECTED_CONFIG_SEMANTIC_SHA256",
    "N0_ROSTER", "build_n1_anchor_pretraining_contract", "load_n1_anchor_pretraining_config",
    "validate_n1_anchor_pretraining_contract",
]
