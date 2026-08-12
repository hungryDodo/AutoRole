"""Unauthorized, write-free lifecycle boundary for the G2b headroom preflight."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Final, NoReturn

from autorole.experiment.g2b_headroom_metric_contract import (
    EXPECTED_CONTRACT_SHA256 as METRIC_RAW_SHA256,
    EXPECTED_SEMANTIC_SHA256 as METRIC_SEMANTIC_SHA256,
    load_headroom_metric_contract,
)
from autorole.experiment.g2b_persistent_fault_contract import (
    EXPECTED_CONTRACT_SHA256 as PARENT_RAW_SHA256,
    EXPECTED_SEMANTIC_SHA256 as PARENT_SEMANTIC_SHA256,
    load_g2b_contract,
)


PROJECT_ROOT: Final = Path(__file__).resolve().parents[3]
SELF_RELATIVE_PATH: Final = "src/autorole/experiment/g2b_headroom_lifecycle.py"
EXPECTED_SELF_NORMALIZED_SHA256: Final = "e2e51cbc41d2c682cdc805b3eac537bfc7a5e3edbb7e5f2df3ab491e5dc84bed"
SOURCE_CLOSURE: Final = (
    ("configs/experiments/g2b_actor_observable_persistent_fault_v1.yaml",
     "74a564ffe5b93a0045267214553273849c6ab978bc6a1a473b17e29f738f92cb"),
    ("configs/experiments/g2b_headroom_metric_contract_v1.yaml",
     "c566598581d9730b6d280bba3f2f38b25ed3596cc12a21220f6fc9e4cc32b104"),
    ("src/autorole/experiment/g2b_persistent_fault_contract.py",
     "babefd047f202d2073566bb548a80761732c085ea3f003e72188a43af9e415fb"),
    ("src/autorole/experiment/g2b_headroom_metric_contract.py",
     "1f32f8be040e82d626bec59bb58a1bf545426f86b84a57d06bebf47ff69e556d"),
    ("src/autorole/experiment/g2b_persistent_fault_simulator.py",
     "d632f63d57c62665180f034f09921bf43bd3509e2b9c97ac0d17c2e797d6bea7"),
    ("src/autorole/experiment/g2b_persistent_fault_simulator_geometry.py",
     "61da7ff18879bcabdcb99d431ad2814514e3383c3e6d78c20f44aa8a7e3ea888"),
    ("src/autorole/experiment/g2b_persistent_fault_simulator_ledger.py",
     "dd625e802197df7670bb876237f764bba3772fd54f793cced2fcfae4e37d0ba1"),
    ("src/autorole/experiment/g2b_persistent_fault_simulator_runtime.py",
     "bd6d984a2072239f2cb30a44e03306007d31358397d68f126ecfdf2495bdff5d"),
    ("src/autorole/experiment/g2b_headroom_accounting.py",
     "893611b9a75d2333d64ca9885c5adcdf24a4e5f6cd691fa1a32160fe2df07a0d"),
    ("src/autorole/experiment/g2b_headroom_core.py",
     "c43fdc446c77dc25b990f3efba69f84323e62f3998477942913efef1007248c6"),
    ("scripts/g2b_headroom_runner_validate.py",
     "499bc53822ba8dbe0f295bf1bdda2ef9b26ce96cd3dfe3336a4c2f8243a23c61"),
    ("uv.lock", "899a6e2f840dbe607a4bf39a9ab302ddef0d8fa92d501ca0d5066ea195c5f07a"),
)
TOP_LEVEL_KEYS: Final = frozenset(
    "schema schema_version contract_id classification risk specification parent metric "
    "reference_ids candidate_id schedule expected_episode_count accounting gate source_closure "
    "execute_authorized ready_to_execute approval_artifact result_artifact execution_blockers "
    "simulator_imported claims plan_sha256".split()
)


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _source_closure() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for relative, expected in SOURCE_CLOSURE:
        actual = sha256((PROJECT_ROOT / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"source closure mismatch: {relative}")
        rows.append({"path": relative, "sha256": expected, "matches": True})
    raw_self = (PROJECT_ROOT / SELF_RELATIVE_PATH).read_bytes()
    normalized_self, replacements = re.subn(
        rb'EXPECTED_SELF_NORMALIZED_SHA256: Final = "[0-9a-f]{64}"',
        b'EXPECTED_SELF_NORMALIZED_SHA256: Final = "' + b"0" * 64 + b'"',
        raw_self,
    )
    if replacements != 1:
        raise ValueError("lifecycle self-normalization field is missing or duplicated")
    actual_self = sha256(normalized_self).hexdigest()
    if actual_self != EXPECTED_SELF_NORMALIZED_SHA256:
        raise ValueError("source closure mismatch: normalized lifecycle source")
    rows.append({
        "path": SELF_RELATIVE_PATH,
        "sha256": EXPECTED_SELF_NORMALIZED_SHA256,
        "hash_mode": "normalized_expected_self_digest_field",
        "matches": True,
    })
    return rows


def _compose_plan() -> dict[str, object]:
    parent = load_g2b_contract()
    metric = load_headroom_metric_contract()
    if (
        parent["contract_sha256"] != PARENT_RAW_SHA256
        or parent["semantic_sha256"] != PARENT_SEMANTIC_SHA256
        or metric["contract_sha256"] != METRIC_RAW_SHA256
        or metric["semantic_sha256"] != METRIC_SEMANTIC_SHA256
    ):
        raise ValueError("parent or metric contract identity changed")
    plan: dict[str, object] = {
        "schema": "autorole.g2b-headroom-runner-plan",
        "schema_version": 1,
        "contract_id": "g2b_headroom_runner_plan_v1",
        "classification": "confirmatory_preflight_child_design_only",
        "risk": "high_research_infrastructure",
        "specification": {
            "intended_behavior": [
                "derive_latency_only_from_integrity_sealed_RuntimeStep_DecisionEvent_delta",
                "derive_logical_work_only_from_frozen_executed_actions_and_frames",
                "recompute_p24_p34_and_causal_EWMA_metrics_without_reference_selection",
            ],
            "forbidden_behavior": [
                "invent_or_accept_nonzero_compute_cycles_without_authoritative_source",
                "accept_caller_supplied_latency_or_aggregate_metric",
                "rollout_96_episodes", "write_result", "create_approval", "hardware", "network",
            ],
            "affected_claims": [
                "headroom_preflight_reproducibility_only_after_future_accounting_closure"
            ],
            "residual_risk": [
                "MCU_compute_cycles_have_no_authoritative_mapping",
                "event_timestamp_delta_requires_a_source_bound_runner_clock",
                "unbound_core_outputs_cannot_establish_headroom",
            ],
        },
        "parent": {"contract_id": parent["contract_id"], "raw_sha256": PARENT_RAW_SHA256,
                   "semantic_sha256": PARENT_SEMANTIC_SHA256},
        "metric": {"contract_id": metric["contract_id"], "raw_sha256": METRIC_RAW_SHA256,
                   "semantic_sha256": METRIC_SEMANTIC_SHA256},
        "reference_ids": ["fixed_budget_static_h1_p24", "fixed_budget_static_h1_p34"],
        "candidate_id": "causal_ack_mask_ewma_h1",
        "schedule": {"phase": "preflight", "seeds": [101, 103, 107],
                     "episode_ids": "range_0_31_inclusive", "matched_fault_no_fault": True,
                     "method_order": "p24_then_p34_freeze_normalizers_then_candidate"},
        "expected_episode_count": 96,
        "accounting": {
            "components": ["tx_byte_hop", "rx_byte_hop", "listen_time_us", "retry_attempt",
                           "decision_latency_us", "compute_cycles", "sense_operation", "role_switch_l1"],
            "decision_latency_us": "sealed_event_completed_us_minus_started_us_no_caller_argument",
            "compute_cycles": "unresolved_logical_operation_counts_only",
            "normalizer": "per_reference_componentwise_mean_over_exact_96_episode_totals",
        },
        "gate": {"task_loss_relative_improvement_min": 0.08,
                 "fault_recovery_auc_relative_improvement_min": 0.10,
                 "minimum_joint_seed_wins": 2,
                 "maximum_total_normalized_cost_increase": 0.02,
                 "pass_rule": "all_conjuncts",
                 "reference_rule": "pass_separately_against_p24_and_p34"},
        "source_closure": _source_closure(),
        "execute_authorized": False,
        "ready_to_execute": False,
        "approval_artifact": None,
        "result_artifact": None,
        "execution_blockers": ["compute_cycles_unresolved", "runner_clock_source_unbound",
                               "independent_execution_approval_absent"],
        "simulator_imported": False,
        "claims": {"allow": ["source_closed_unauthorized_dry_plan_exists",
                              "unbound_metric_recomputation_core_exists"],
                   "deny": ["preflight_executed", "headroom_established", "marl_authorized",
                             "paper_eligible", "physical_or_energy_evidence"]},
    }
    plan["plan_sha256"] = sha256(_canonical(plan)).hexdigest()
    return plan


def validate_headroom_dry_plan(plan: Mapping[str, object]) -> None:
    """Require byte-for-byte semantic equality with a freshly source-closed plan."""

    if not isinstance(plan, Mapping) or frozenset(plan) != TOP_LEVEL_KEYS:
        raise ValueError("headroom dry-plan schema changed")
    expected = _compose_plan()
    if dict(plan) != expected:
        raise ValueError("headroom dry plan differs from frozen source-closed semantics")


def build_headroom_dry_plan() -> dict[str, object]:
    """Return the deterministic plan without importing or running the simulator."""

    plan = _compose_plan()
    validate_headroom_dry_plan(plan)
    return plan


def execute_headroom_preflight(*_args: object, **_kwargs: object) -> NoReturn:
    """Fail before simulator import, schedule generation, artifact creation, or output."""

    raise PermissionError(
        "G2b headroom execution is unauthorized: compute cycles and runner clock remain unresolved"
    )


__all__ = [
    "SOURCE_CLOSURE", "build_headroom_dry_plan", "execute_headroom_preflight",
    "validate_headroom_dry_plan",
]
