"""Strict design-only contract for the G2b headroom metric and policies.

Loading validates local source bytes but never imports the simulator, creates a schedule,
executes a rollout, reads a dataset, or writes an artifact.
"""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any, Final

import yaml
from yaml.events import AliasEvent

from autorole.experiment.g2b_persistent_fault_contract import (
    EXPECTED_CONTRACT_SHA256 as PARENT_RAW_SHA256,
    EXPECTED_SEMANTIC_SHA256 as PARENT_SEMANTIC_SHA256,
    load_g2b_contract,
)


PROJECT_ROOT: Final = Path(__file__).resolve().parents[3]
CONTRACT_PATH: Final = (
    PROJECT_ROOT / "configs" / "experiments" / "g2b_headroom_metric_contract_v1.yaml"
)
EXPECTED_CONTRACT_SHA256: Final = "c566598581d9730b6d280bba3f2f38b25ed3596cc12a21220f6fc9e4cc32b104"
EXPECTED_SEMANTIC_SHA256: Final = "ef51347af6e0861bf0bc8e5dd57885dd9549eda25ee1a1a7ed54e9eb3cc43e71"
TOP_LEVEL_KEYS: Final = frozenset(
    "schema schema_version contract_id status classification paper_eligible execution parent "
    "route_decision policy metric cost schedule gate source_closure claims".split()
)
SECTION_SHA256: Final = {
    "execution": "861e0207a25f5ae19e2f36820a63066811560491028c635b0e5ab4b5d5c351b4",
    "parent": "43d76c054d2da0bd22b484c7547bf711f1144fdf584ca8c8f2a434a6ab1b9e05",
    "route_decision": "a3965bac21a163f5a45de83588fa726a476b504497674062bfb3e6e647fe0848",
    "policy": "09a4ff18d310a7bf9d693ac4618520e5fb4c29a1b165d35e64d5b57dfce4a4bf",
    "metric": "1501e59046199ba10876893df39ab91859a082d7dfffc4d4d0e675d80e18191f",
    "cost": "af71e8e40cf401939c7767667e112991de1117a5dff9ca596603e05c5d98f5bd",
    "schedule": "d212baa0b10bdbb7c0e122a3d210c78d99226b3e1575db01c11cf25ef787401a",
    "gate": "78dabf4e10f7fd5d27bd6b3797e48ae1012f144834c6cce1706d6568baf4b643",
    "source_closure": "95759f7b8e65542fd4cd78e292b6e48fc1016176d82bff0b17204cd4761a501b",
    "claims": "119ec8fc6e9ed7a9cd44606306ce31b7e78af674ab3ee12b72db1837ded26fe2",
}
SOURCE_PATHS: Final = (
    "configs/experiments/g2b_actor_observable_persistent_fault_v1.yaml",
    "src/autorole/experiment/g2b_persistent_fault_contract.py",
    "src/autorole/experiment/g2b_persistent_fault_simulator.py",
    "src/autorole/experiment/g2b_persistent_fault_simulator_geometry.py",
    "src/autorole/experiment/g2b_persistent_fault_simulator_ledger.py",
    "src/autorole/experiment/g2b_persistent_fault_simulator_runtime.py",
)
SOURCE_SHA256: Final = (
    PARENT_RAW_SHA256,
    "babefd047f202d2073566bb548a80761732c085ea3f003e72188a43af9e415fb",
    "d632f63d57c62665180f034f09921bf43bd3509e2b9c97ac0d17c2e797d6bea7",
    "61da7ff18879bcabdcb99d431ad2814514e3383c3e6d78c20f44aa8a7e3ea888",
    "dd625e802197df7670bb876237f764bba3772fd54f793cced2fcfae4e37d0ba1",
    "bd6d984a2072239f2cb30a44e03306007d31358397d68f126ecfdf2495bdff5d",
)
COST_COMPONENTS: Final = (
    "tx_byte_hop", "rx_byte_hop", "listen_time_us", "retry_attempt",
    "decision_latency_us", "compute_cycles", "sense_operation", "role_switch_l1",
)
REMOTE_PATHS: Final = ("p24", "p34")


class _StrictLoader(yaml.SafeLoader):
    """YAML loader that rejects aliases and duplicate mapping keys."""

    def compose_node(self, parent: Any, index: Any) -> Any:
        if self.check_event(AliasEvent):
            raise ValueError("YAML aliases are forbidden")
        return super().compose_node(parent, index)


def _construct_unique_mapping(
    loader: _StrictLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    output: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in output:
            raise ValueError(f"duplicate YAML key: {key}")
        output[key] = loader.construct_object(value_node, deep=deep)
    return output


_StrictLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def _canonical_sha(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _exact_number(value: object, expected: float, message: str) -> None:
    _require(
        type(value) in (int, float)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) == expected,
        message,
    )


def _validate_execution(contract: Mapping[str, Any]) -> None:
    execution = contract["execution"]
    _require(
        execution["mode"] == "design_only"
        and execution["execute_authorized"] is False
        and execution["ready_to_execute"] is False
        and execution["approval_artifact"] is None
        and execution["result_artifact"] is None,
        "execution must remain unauthorized design-only",
    )


def _validate_parent(contract: Mapping[str, Any]) -> dict[str, Any]:
    parent_report = load_g2b_contract()
    parent = contract["parent"]
    _require(
        parent["contract_id"] == parent_report["contract_id"]
        and parent["contract_sha256"] == parent_report["contract_sha256"] == PARENT_RAW_SHA256
        and parent["semantic_sha256"] == parent_report["semantic_sha256"] == PARENT_SEMANTIC_SHA256
        and parent["graph_sha256"] == parent_report["contract"]["topology"]["graph_sha256"]
        and parent["route_table_sha256"] == parent_report["contract"]["routing"]["path_table_sha256"],
        "parent contract, graph, or route binding changed",
    )
    return parent_report["contract"]


def _validate_route(contract: Mapping[str, Any]) -> None:
    route = contract["route_decision"]
    _require(route["learned_decoder"] is False, "decoder must remain deterministic and unlearned")
    _exact_number(route["missing_prediction_penalty"], 2.0, "geometry missing penalty changed")
    _require(
        route["selected"] == "per_payload_inverse_polar_then_coordinate_mean"
        and route["range_inverse"] == "sqrt(max(1/max(range_signal,0.25)-0.05,0))"
        and route["per_payload_coordinate"]
        == "node_xy_plus_distance_times_cos_bearing_and_sin_bearing"
        and route["coordinate_projection"] == "clip_each_axis_to_closed_unit_interval"
        and route["fusion"]
        == "unweighted_arithmetic_mean_of_valid_h0_and_delivered_remote_estimates",
        "geometry decoder semantics changed",
    )


def _validate_policy(contract: Mapping[str, Any], parent: Mapping[str, Any]) -> None:
    policy = contract["policy"]
    reference, candidate = policy["reference"], policy["candidate"]
    zero_roles = [[0.0] * 5 for _ in range(5)]
    _require(
        reference["ids"] == ["fixed_budget_static_h1_p24", "fixed_budget_static_h1_p34"]
        and reference["data_routes"] == list(REMOTE_PATHS)
        and reference["selection"] == "none_both_arms_retained"
        and reference["preflight_outcome_selection"] == "forbidden"
        and reference["comparison_rule"]
        == "candidate_must_pass_every_gate_against_each_reference_arm"
        and reference["cadence"] == "every_step_same_arm_path"
        and reference["role_vectors_by_node"] == zero_roles,
        "reference arms, no-selection rule, role, or cadence changed",
    )
    headroom = parent["headroom_preflight"]
    _exact_number(candidate["ewma_alpha"], float(headroom["ewma_alpha"]), "candidate EWMA changed")
    _exact_number(
        candidate["initial_edge_delivery_estimate"],
        float(headroom["initial_link_delivery_estimate"]),
        "candidate initial estimate changed",
    )
    _require(
        candidate["data_paths"] == list(REMOTE_PATHS)
        and candidate["uses_fault_labels"] is False
        and candidate["uses_current_or_future_ack"] is False
        and candidate["uses_oracle_or_global_state"] is False
        and candidate["update_timing"]
        == "before_action_t_from_node4_observation_completed_at_t_minus_1",
        "candidate policy is no longer causal and actor-legal",
    )


def _validate_metric_cost_gate(contract: Mapping[str, Any], parent: Mapping[str, Any]) -> None:
    metric = contract["metric"]
    _exact_number(metric["task"]["normalizer"], 2.0, "task normalizer changed")
    _exact_number(metric["task"]["missing_prediction_loss"], 1.0, "task missing loss changed")
    recovery = metric["recovery"]
    _require(
        type(recovery["within_10_percent_persistence_steps"]) is int
        and recovery["within_10_percent_persistence_steps"] == 8
        and recovery["auc_rule"] == "arithmetic_mean_over_steps_64_through_255_inclusive",
        "recovery functional changed",
    )
    cost = contract["cost"]
    _require(cost["components"] == list(COST_COMPONENTS), "cost components changed")
    _exact_number(cost["maximum_increase"], 0.02, "cost maximum increase changed")
    _require(
        cost["runtime_accounting"]["status"] == "unresolved_execution_precondition"
        and cost["runtime_accounting"]["arbitrary_caller_values"] == "forbidden",
        "cost runtime precondition was weakened",
    )
    schedule = contract["schedule"]
    _require(
        schedule["seeds"] == [101, 103, 107]
        and schedule["episode_ids"] == "range_0_31_inclusive"
        and schedule["episodes_per_seed"] == 32
        and schedule["expected_episode_count"] == 96
        and schedule["both_reference_arms_use_exact_same_preflight_schedules"] is True
        and schedule["candidate_compared_to_each_arm_without_reference_selection"] is True,
        "schedule must remain the exact parent preflight schedule",
    )
    source = parent["headroom_preflight"]
    gate = contract["gate"]
    inherited = (
        ("task_loss_relative_improvement_min", "task_loss_relative_improvement_min"),
        ("fault_recovery_auc_relative_improvement_min", "fault_recovery_auc_relative_improvement_min"),
        ("minimum_joint_seed_wins", "minimum_seed_wins"),
        ("maximum_total_normalized_cost_increase", "maximum_total_normalized_cost_increase"),
    )
    for child_name, parent_name in inherited:
        _exact_number(gate[child_name], float(source[parent_name]), f"gate {child_name} changed")
    _require(gate["pass_rule"] == source["pass_rule"] == "all_conjuncts", "gate pass rule changed")
    _require(
        gate["reference_arm_rule"]
        == "all_conjuncts_must_pass_separately_against_p24_and_p34",
        "gate reference-arm rule changed",
    )


def _validate_source_closure(contract: Mapping[str, Any]) -> list[dict[str, object]]:
    closure = contract["source_closure"]
    expected = [
        {"path": path, "sha256": digest}
        for path, digest in zip(SOURCE_PATHS, SOURCE_SHA256, strict=True)
    ]
    _require(closure == expected, "source closure roster or hashes changed")
    report: list[dict[str, object]] = []
    for row in expected:
        path = PROJECT_ROOT / row["path"]
        actual = sha256(path.read_bytes()).hexdigest()
        _require(actual == row["sha256"], f"source closure mismatch: {row['path']}")
        report.append({**row, "matches": True})
    return report


def validate_headroom_metric_contract(contract: Mapping[str, Any]) -> None:
    """Validate all frozen semantics without executing the preflight."""

    _require(isinstance(contract, Mapping), "contract must be a mapping")
    _require(frozenset(contract) == TOP_LEVEL_KEYS, "contract schema keys changed")
    _require(
        contract["schema"] == "autorole.g2b-headroom-metric-contract"
        and type(contract["schema_version"]) is int
        and contract["schema_version"] == 1
        and contract["contract_id"] == "g2b_headroom_metric_contract_v1",
        "contract schema identity changed",
    )
    _require(contract["paper_eligible"] is False, "paper eligibility is forbidden")
    _validate_execution(contract)
    parent = _validate_parent(contract)
    _validate_route(contract)
    _validate_policy(contract, parent)
    _validate_metric_cost_gate(contract, parent)
    _validate_source_closure(contract)
    for section, expected in SECTION_SHA256.items():
        _require(_canonical_sha(contract[section]) == expected, f"{section} frozen section changed")
    _require(_canonical_sha(contract) == EXPECTED_SEMANTIC_SHA256, "contract semantic hash changed")


def load_headroom_metric_contract(
    path: Path = CONTRACT_PATH,
    *,
    require_canonical_path: bool = True,
    require_expected_sha: bool = True,
) -> dict[str, Any]:
    """Load the design contract and return only validation metadata and semantics."""

    resolved = path.resolve()
    if require_canonical_path and resolved != CONTRACT_PATH.resolve():
        raise ValueError("contract must use the canonical path")
    raw = resolved.read_bytes()
    raw_sha = sha256(raw).hexdigest()
    if require_expected_sha and raw_sha != EXPECTED_CONTRACT_SHA256:
        raise ValueError("contract raw SHA-256 mismatch")
    document = yaml.load(raw.decode("utf-8"), Loader=_StrictLoader)
    if not isinstance(document, Mapping):
        raise ValueError("contract must be a mapping")
    contract = dict(document)
    validate_headroom_metric_contract(contract)
    return {
        "schema": contract["schema"],
        "contract_id": contract["contract_id"],
        "contract_sha256": raw_sha,
        "semantic_sha256": _canonical_sha(contract),
        "execute_authorized": False,
        "ready_to_execute": False,
        "paper_eligible": False,
        "runtime_accounting_ready": False,
        "source_closure": _validate_source_closure(contract),
        "contract": contract,
    }


__all__ = [
    "CONTRACT_PATH",
    "EXPECTED_CONTRACT_SHA256",
    "EXPECTED_SEMANTIC_SHA256",
    "load_headroom_metric_contract",
    "validate_headroom_metric_contract",
]
