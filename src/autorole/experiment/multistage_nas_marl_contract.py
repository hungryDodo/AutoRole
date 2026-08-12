"""Strict, read-only validation for the staged NAS/pretraining/MARL design."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import yaml
from yaml.events import AliasEvent

from autorole.experiment.multistage_nas_marl_evidence import (
    validate_baselines_metrics_and_kills,
    validate_statistics_and_evidence,
)
from autorole.experiment.multistage_nas_marl_schema import (
    validate_exact_nested_schema,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_PATH = (
    PROJECT_ROOT
    / "configs"
    / "experiments"
    / "multistage_nas_crossdata_marl_design_v1.yaml"
)
EXPECTED_CONTRACT_SHA256 = "c910cf186b64e66d76dcaff0cf5f7d997a850fb2a29206c44efd720879a07817"
EXPECTED_SEMANTIC_SHA256 = "b629107a352d9cf248908dcb2807de28755f9a45133d0b7200b071b66d39fa43"

EXPECTED_STAGES = [
    "n0_structure_and_graph_suite_freeze",
    "n1_anchor_pretraining",
    "g2_parent_gate",
    "n2_opportunity_transfer",
    "n3_pareto_promotion",
    "n4_marl_screen",
    "g3_formal_comparison",
]
EXPECTED_ACTIONS = ["sense", "query", "respond", "relay", "fuse", "role"]
EXPECTED_FAMILIES = ["gru_mlp", "tcn_gru", "set_message_gru"]
EXPECTED_TIERS = ["micro", "small", "base", "large"]
EXPECTED_DATASETS = [
    "opportunity_upper_body_imu",
    "uci_hydraulic_ps1",
    "indoor_fire",
    "intel_lab",
]
EXPECTED_TRANSFER_REGIMES = [
    "scratch",
    "pretrained_frozen",
    "pretrained_finetune",
]
EXPECTED_COST_COMPONENTS = [
    "sense",
    "tx_byte_hop",
    "rx_byte_hop",
    "listen_time_us",
    "retry_attempt",
    "decision_latency_us",
    "compute_tier_cycles",
    "role_switch_l1",
]
EXPECTED_FORMAL_SEEDS = [7, 13, 23, 31, 47]
EXPECTED_DATASET_SPLITS = [
    (["S1", "S2"], ["S3", "S4"]),
    (["train", "validation"], ["test"]),
    (["train", "validation"], ["test"]),
    (["train", "validation"], ["test"]),
]
class _StrictLoader(yaml.SafeLoader):
    def compose_node(self, parent: Any, index: Any) -> Any:
        if self.check_event(AliasEvent):
            raise ValueError("YAML aliases are forbidden in the experiment contract")
        return super().compose_node(parent, index)


def _construct_unique_mapping(
    loader: _StrictLoader, node: yaml.MappingNode, deep: bool = False
) -> dict:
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


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _sequence(value: Any, name: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a sequence")
    return value


def _exact_keys(value: Any, expected: set[str], name: str) -> Mapping[str, Any]:
    mapping = _mapping(value, name)
    actual = set(mapping)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"{name} has unexpected keys; missing={missing}, extra={extra}")
    return mapping


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _validate_execution(contract: Mapping[str, Any]) -> None:
    execution = _exact_keys(
        contract["execution"],
        {
            "mode",
            "execute_authorized",
            "ready_to_execute",
            "approval_artifact",
            "result_artifact",
            "nas_executed",
            "data_pretraining_executed",
            "marl_executed",
            "hardware_executed",
            "forbidden_entrypoints",
        },
        "execution",
    )
    _require(execution["mode"] == "design_only", "execution mode must be design_only")
    for key in (
        "execute_authorized",
        "ready_to_execute",
        "nas_executed",
        "data_pretraining_executed",
        "marl_executed",
        "hardware_executed",
    ):
        _require(execution[key] is False, f"{key} must remain false")
    _require(
        execution["approval_artifact"] is None
        and execution["result_artifact"] is None,
        "design contract cannot contain approval or result artifacts",
    )
    _require(
        list(execution["forbidden_entrypoints"])
        == ["data_load", "nas_search", "training", "marl_rollout", "board", "radio", "ppk2"],
        "execution forbidden entrypoints changed",
    )


def _validate_scope_and_entry(contract: Mapping[str, Any]) -> None:
    scope = _mapping(contract["scope"], "scope")
    _require(list(scope.get("sequence", [])) == EXPECTED_STAGES, "stage sequence changed")
    _require(
        scope.get("preserves_current_g2_contract_byte_for_byte") is True,
        "current G2 contract must remain byte-for-byte preserved",
    )
    _require(
        scope.get("modifies_ota_or_wired_or_deployable_paths") is False,
        "OTA, wired, and deployable paths are outside scope",
    )
    _require(
        scope.get("historical_negative_routes_rerun") is False,
        "historical negative routes cannot be rerun",
    )
    entry = _mapping(contract["entry_gate"], "entry_gate")
    pre_g2 = _mapping(entry["pre_g2"], "entry_gate.pre_g2")
    _require(
        list(pre_g2["allowed_stages"]) == EXPECTED_STAGES[:2]
        and list(pre_g2["allowed_datasets"])
        == ["uci_hydraulic_ps1", "indoor_fire", "intel_lab"],
        "pre-G2 scope must contain only N0 and anchor pretraining",
    )
    _require(
        pre_g2["required_separate_child_approval"] is True
        and pre_g2["opportunity_access"] == "forbidden"
        and pre_g2["marl_or_result_claim"] == "forbidden"
        and pre_g2["task_selector_or_role_policy_training"] == "forbidden",
        "pre-G2 work forbids OPPORTUNITY, MARL, selector/role-policy training, and claims",
    )
    parent = _mapping(entry["parent_gate"], "entry_gate.parent_gate")
    _require(
        parent["required_predecessor"] == "current_opportunity_g2_one_shot"
        and parent["required_terminal_decision"] == "pass",
        "post-G2 stages require a current G2 PASS",
    )
    _require(
        parent["on_failure"]
        == "stop_this_contract_and_follow_existing_persistent_fault_g2b_route",
        "G2 failure must stop this contract instead of using NAS as a rescue",
    )
    _require(parent["g2_data_reuse_for_rescue"] == "forbidden", "G2 rescue is forbidden")
    post_g2 = _mapping(entry["post_g2"], "entry_gate.post_g2")
    _require(
        list(post_g2["allowed_stages"]) == EXPECTED_STAGES[3:]
        and post_g2["opportunity_access"] == "approved_child_only"
        and post_g2["marl_access"]
        == "approved_child_only_after_transfer_and_promotion",
        "OPPORTUNITY transfer, N4, and G3 must remain post-G2 child-only",
    )
    _require(
        entry["s3_access"] == "forbidden" and entry["s4_access"] == "forbidden",
        "S3 and S4 must remain forbidden",
    )


def _validate_routes(contract: Mapping[str, Any]) -> None:
    route_evaluation = _mapping(contract["route_evaluation"], "route_evaluation")
    routes = list(_sequence(route_evaluation.get("routes"), "route_evaluation.routes"))
    _require(len(routes) == 3, "route evaluation must contain exactly three routes")
    _require([route.get("rank") for route in routes] == [1, 2, 3], "route ranks changed")
    _require(
        [route.get("disposition") for route in routes]
        == ["selected", "retained_pivot_and_baseline", "rejected_fatal_flaw"],
        "route dispositions changed",
    )


def _validate_datasets(contract: Mapping[str, Any]) -> None:
    datasets = list(_sequence(contract["datasets"], "datasets"))
    _require([item.get("id") for item in datasets] == EXPECTED_DATASETS, "dataset roster changed")
    dataset_keys = {
        "id",
        "role",
        "node_semantics",
        "source_binding",
        "group_unit",
        "allowed_train_design",
        "forbidden_namespaces",
        "split_groups_pairwise_disjoint",
        "split_manifest_hash_required",
        "window_cross_group",
        "reset_at_group_boundary",
        "normalization",
        "adapter",
    }
    for index, item in enumerate(datasets):
        dataset = _exact_keys(item, dataset_keys, f"datasets[{index}]")
        allowed, forbidden = EXPECTED_DATASET_SPLITS[index]
        _require(
            list(dataset["allowed_train_design"]) == allowed
            and list(dataset["forbidden_namespaces"]) == forbidden,
            "dataset split namespaces changed",
        )
        _require(
            dataset["split_groups_pairwise_disjoint"] is True
            and dataset["split_manifest_hash_required"] is True,
            "dataset split and provenance manifests must be isolated and hashed",
        )
        _require(bool(dataset["source_binding"]), "dataset provenance source must be bound")
        _require(dataset["window_cross_group"] == "forbidden", "windows cannot cross groups")
        _require(dataset["reset_at_group_boundary"] is True, "group resets are mandatory")
        normalization = _exact_keys(
            dataset["normalization"],
            {"method", "fit_scope", "statistics_shared_across_datasets", "missing_value"},
            f"datasets[{index}].normalization",
        )
        _require(
            normalization["fit_scope"] == "train_groups_within_outer_fold_only",
            "normalization must fit train groups within each outer fold only",
        )
        _require(
            normalization["statistics_shared_across_datasets"] is False,
            "normalization statistics cannot be shared across datasets",
        )
        _require(
            normalization["missing_value"] == "numeric_zero_plus_binary_mask_zero",
            "missing-value normalization contract changed",
        )
        adapter = _mapping(dataset["adapter"], f"datasets[{index}].adapter")
        _require(adapter.get("ownership") == "dataset_specific", "adapters must be dataset-specific")


def _validate_topology_actions_and_routing(contract: Mapping[str, Any]) -> None:
    topology = _mapping(contract["topology"], "topology")
    _require(
        topology["mode"] == "per_experiment_preregistered_static_graph_suite"
        and topology["physical_topology_mutable"] is False
        and topology["topology_is_search_axis"] is False
        and topology["dynamic_edge_addition_or_removal"] == "forbidden",
        "physical topology must be fixed per experiment and excluded from search",
    )
    _require(
        topology["graph_hash_required_before_experiment_access"] is True
        and topology["graph_hash_must_match_approved_child"] is True
        and topology["same_graph_for_all_methods_seeds_budgets_within_experiment"] is True,
        "each experiment needs one approved static graph hash for every arm",
    )
    graph_suite = list(_sequence(topology["graph_suite"], "topology.graph_suite"))
    _require(
        [(item["experiment_scope"], item["dataset_id"]) for item in graph_suite]
        == [
            ("uci_anchor_pretraining", "uci_hydraulic_ps1"),
            ("indoor_anchor_pretraining", "indoor_fire"),
            ("intel_anchor_pretraining", "intel_lab"),
            ("opportunity_post_g2_transfer_and_marl", "opportunity_upper_body_imu"),
        ],
        "topology graph_suite roster or order changed",
    )
    _require(
        all(item["graph_sha256"] is None for item in graph_suite)
        and all(
            item["hash_state"] == "required_in_approved_child_before_experiment"
            for item in graph_suite
        ),
        "topology graph_suite hashes must be bound in each approved child before access",
    )
    _require(
        graph_suite[-1]["graph_semantics"]
        == "registered_static_policy_graph_not_physical_radio_measurement"
        and topology["physical_opportunity_radio_claim"] is False
        and topology["cross_dataset_topology_transfer_claim"] is False,
        "OPPORTUNITY physical-radio or cross-dataset topology claim is forbidden",
    )
    actions = _mapping(contract["runtime_actions"], "runtime_actions")
    _require(list(actions.get("dynamic_actions", [])) == EXPECTED_ACTIONS, "dynamic actions must be exactly sense/query/respond/relay/fuse/role")
    _require(actions.get("hard_projection_required") is True, "runtime actions require hard projection")
    routing = _mapping(contract["routing"], "routing")
    _require(list(routing.get("allowed_hops", [])) == [0, 1, 2, 3], "allowed hop set must be h=0/1/2/3")
    _require(
        routing["over_hop_cap_action"] == "drop_and_charge_realized_attempts",
        "over-hop-cap payloads must drop and charge all realized attempts",
    )
    _require(routing.get("hop_count_penalty") is None, "blind hop-count penalty is forbidden")
    _require(routing.get("hop_is_reporting_stratum_not_objective") is True, "hop count is a reporting stratum")
    _require(routing.get("no_free_critic_only_multihop_context") is True, "multi-hop context cannot be free")


def _validate_nas_pretraining_and_promotion(contract: Mapping[str, Any]) -> None:
    nas = _mapping(contract["nas"], "nas")
    families = list(_sequence(nas.get("families"), "nas.families"))
    _require(len(families) == 3, "NAS must contain exactly three model families")
    _require([family.get("id") for family in families] == EXPECTED_FAMILIES, "NAS family IDs changed")
    tiers = list(_sequence(nas.get("parameter_tiers"), "nas.parameter_tiers"))
    _require(len(tiers) == 4, "NAS must contain exactly four parameter tiers")
    _require([tier.get("id") for tier in tiers] == EXPECTED_TIERS, "parameter tier IDs changed")
    previous_max = 999
    for tier in tiers:
        minimum = tier.get("minimum_shared_parameters")
        maximum = tier.get("maximum_shared_parameters")
        _require(
            isinstance(minimum, int)
            and not isinstance(minimum, bool)
            and isinstance(maximum, int)
            and not isinstance(maximum, bool)
            and minimum == previous_max + 1
            and maximum >= minimum,
            "parameter tiers must be contiguous positive integer ranges",
        )
        previous_max = maximum
    expected_candidates = len(families) * len(tiers)
    _require(nas.get("candidate_grid_size") == expected_candidates == 12, "NAS candidate count must be twelve")
    _require(nas.get("topology_is_search_axis") is False, "topology cannot be a NAS axis")
    _require(nas.get("exact_parameter_count_required") is True, "exact parameter counts are required")
    pretraining = _mapping(contract["pretraining"], "pretraining")
    _require(
        list(pretraining["pre_g2_allowed_datasets"])
        == ["uci_hydraulic_ps1", "indoor_fire", "intel_lab"]
        and pretraining["opportunity_access_before_g2"] == "forbidden"
        and pretraining["marl_or_role_policy_optimization_before_g2"] == "forbidden",
        "pre-G2 pretraining must be anchor-only without OPPORTUNITY or MARL",
    )
    _require(
        list(pretraining["shared_components"])
        == ["sensor_encoder_core", "mailbox_encoder", "recurrent_state", "message_core"],
        "pretraining shared components changed",
    )
    _require(
        list(pretraining["dataset_specific_components"])
        == ["raw_adapter", "normalization", "task_head", "label_mapping"],
        "dataset-specific pretraining components changed",
    )
    _require(
        list(pretraining["pre_g2_anchor_supervised_objectives"])
        == ["uci_reconstruction_head", "indoor_event_head", "intel_graph_context_head"]
        and list(pretraining["post_g2_opportunity_objectives"])
        == ["opportunity_activity_or_persistent_recovery_head"],
        "pretraining objectives crossed the G2 boundary",
    )
    _require(pretraining.get("selection_never_reads_outer_held_or_sealed_test") is True, "pretraining selection leaked held data")
    _require(pretraining.get("parent_lineage_and_adapter_hashes_required") is True, "pretraining lineage hashes are required")
    transfer = _mapping(contract["transfer_comparison"], "transfer_comparison")
    _require(list(transfer.get("regimes", [])) == EXPECTED_TRANSFER_REGIMES, "transfer regimes must be scratch/pretrained-frozen/pretrained-finetune")
    _require(transfer.get("matched_total_update_budget") is True, "transfer update budgets must match")
    _require(transfer.get("no_extra_finetune_epochs") is True, "fine-tuning cannot receive extra epochs")
    promotion = _mapping(contract["promotion"], "promotion")
    _require(
        isinstance(promotion.get("maximum_marl_candidates"), int)
        and 0 < promotion["maximum_marl_candidates"] <= 3,
        "promotion must admit at most three MARL candidates",
    )
    _require(promotion.get("provisional_energy_is_not_pareto_axis") is True, "provisional energy cannot enter Pareto selection")
    _require(promotion.get("measured_energy_is_not_available") is True, "measured energy is unavailable at this design stage")


def _validate_g3_and_costs(contract: Mapping[str, Any]) -> None:
    matrix = _mapping(contract["g3_matrix"], "g3_matrix")
    screen = _mapping(matrix.get("n4_screen"), "g3_matrix.n4_screen")
    screen_runs = 3 * len(EXPECTED_TRANSFER_REGIMES) * len(screen.get("seeds", []))
    _require(screen.get("maximum_training_runs") == screen_runs == 27, "N4 screen budget must be 27 runs")
    _require(list(matrix.get("formal_seeds", [])) == EXPECTED_FORMAL_SEEDS, "G3 requires five formal seeds")
    _require(len(set(matrix["formal_seeds"])) == 5, "G3 formal seeds must be unique")
    methods = list(_sequence(matrix.get("core_methods"), "g3_matrix.core_methods"))
    budgets = list(_sequence(matrix.get("budget_points"), "g3_matrix.budget_points"))
    transfer = list(_sequence(matrix.get("transfer_ablation_regimes"), "g3 transfer regimes"))
    formal_runs = len(methods) * len(budgets) * 5 + (len(transfer) - 1) * 5
    _require(matrix.get("maximum_formal_training_runs") == formal_runs == 130, "G3 formal run budget must be 130")
    _require(matrix.get("same_windows_faults_topology_and_protocol") is True, "G3 arms must be paired")
    cost = _mapping(contract["cost_model"], "cost_model")
    _require(list(cost.get("charged_components", [])) == EXPECTED_COST_COMPONENTS, "charged cost components changed")
    _require(
        cost["tx_byte_hop_includes_headers_and_all_attempts"] is True,
        "TX byte-hop must include headers and every attempt",
    )
    _require(
        cost["rx_byte_hop_counts_delivered_frame_bytes_per_receiver"] is True,
        "RX byte-hop must count delivered bytes at every receiver",
    )
    retry = _mapping(
        cost["retry_cost_not_double_counted"],
        "cost_model.retry_cost_not_double_counted",
    )
    _require(
        retry["tx_energy_uses_attempt_bytes"] is True
        and retry["retry_attempt_is_separate_protocol_constraint_and_diagnostic"] is True,
        "retry_cost_not_double_counted semantics changed",
    )
    _require(cost.get("no_blind_hop_penalty") is True, "hop-count penalty cannot replace realized costs")
    _require(cost.get("listen_cost_uses_actual_radio_on_time") is True, "listen cost must use actual time")
    _require(cost.get("compute_cost_uses_executed_tiers_not_requested_gates") is True, "compute cost must use realized execution")
    _require(cost["switch_cost_uses_executed_role_change"] is True, "switch cost must use executed roles")
    lagrangian = _mapping(cost.get("lagrangian"), "cost_model.lagrangian")
    _require(
        list(lagrangian["independent_cost_critics"])
        == ["byte_hop", "listen", "retry", "latency", "compute", "switch"],
        "lagrangian cost critics changed",
    )
    _require(lagrangian.get("raw_units_retained_for_reporting") is True, "raw cost units must be retained")
    _require(lagrangian.get("normalization_only_inside_optimizer") is True, "cost normalization cannot change reports")


def _validate_claims_and_retention(contract: Mapping[str, Any]) -> None:
    retention = _mapping(contract["retention"], "retention")
    _require(retention.get("output_must_not_exist_for_design_acceptance") is True, "design acceptance requires absent output")
    _require(retention.get("future_create_once") is True, "future outputs must be create-once")
    claims = _mapping(contract["claims"], "claims")
    allow = list(_sequence(claims.get("allowlist"), "claims.allowlist"))
    deny = list(_sequence(claims.get("denylist"), "claims.denylist"))
    _require(not set(allow).intersection(deny), "claim allowlist and denylist overlap")
    for required in (
        "experiment_executed",
        "g2_passed",
        "architecture_optimal",
        "marl_converged",
        "absolute_energy_claim",
        "deployment_or_hardware_acceptance",
    ):
        _require(required in deny, f"claim denylist is missing {required}")


def _semantic_sha256(contract: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        contract,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256(canonical).hexdigest()


def validate_multistage_contract(contract: Mapping[str, Any]) -> dict[str, Any]:
    """Validate design semantics without accessing datasets, runs, or hardware."""

    validate_exact_nested_schema(contract)
    document = _mapping(contract, "contract")
    _require(document["schema"] == "autorole.multistage-nas-crossdata-marl.design", "contract schema changed")
    _require(document["schema_version"] == 1, "contract schema version changed")
    _require(document["contract_id"] == "autorole_multistage_nas_crossdata_marl_design_v1", "contract ID changed")
    _require(document["status"] == "frozen_design_not_executed", "contract status changed")
    _require(
        document["classification"] == "exploratory_staged_pre_and_post_g2_design",
        "contract classification changed",
    )
    _require(document["paper_eligible"] is False, "design cannot be paper eligible")
    _validate_execution(document)
    _validate_scope_and_entry(document)
    _validate_routes(document)
    _validate_datasets(document)
    _validate_topology_actions_and_routing(document)
    _validate_nas_pretraining_and_promotion(document)
    _validate_g3_and_costs(document)
    validate_statistics_and_evidence(document)
    validate_baselines_metrics_and_kills(document)
    _validate_claims_and_retention(document)
    semantic_digest = _semantic_sha256(document)
    _require(
        semantic_digest == EXPECTED_SEMANTIC_SHA256,
        "contract semantic digest changed",
    )
    return {
        "schema": document["schema"],
        "contract_id": document["contract_id"],
        "status": document["status"],
        "execute_authorized": False,
        "stages": list(document["scope"]["sequence"]),
        "candidate_count": document["nas"]["candidate_grid_size"],
        "maximum_marl_candidates": document["promotion"]["maximum_marl_candidates"],
        "formal_seed_count": document["statistics"]["formal_seed_count"],
        "semantic_sha256": semantic_digest,
    }


def load_multistage_contract(
    path: Path | str = CONTRACT_PATH,
    *,
    require_canonical_path: bool = True,
    require_expected_sha: bool = True,
) -> dict[str, Any]:
    """Load the exact design file with duplicate-key and external-hash checks."""

    contract_path = Path(path).resolve()
    if require_canonical_path and contract_path != CONTRACT_PATH.resolve():
        raise ValueError("multistage design must be loaded from the canonical contract path")
    raw = contract_path.read_bytes()
    digest = sha256(raw).hexdigest()
    if require_expected_sha and digest != EXPECTED_CONTRACT_SHA256:
        raise ValueError("multistage contract SHA-256 does not match the code-side pin")
    try:
        document = yaml.load(raw.decode("utf-8"), Loader=_StrictLoader)
    except UnicodeDecodeError as exc:
        raise ValueError("multistage contract must be UTF-8 YAML") from exc
    report = validate_multistage_contract(_mapping(document, "contract"))
    return {**report, "contract_sha256": digest, "contract": document}


__all__ = [
    "CONTRACT_PATH",
    "EXPECTED_CONTRACT_SHA256",
    "load_multistage_contract",
    "validate_multistage_contract",
]
