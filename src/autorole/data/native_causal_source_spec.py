"""Fail-closed admission checks for prospective native causal data sources."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping


SCHEMA_ID = "autorole.native-causal-multinode-source.v1"
ACCOUNTING_AXES = ("sensing", "compute", "tx", "rx", "listening", "retry", "latency")
MIN_TRAIN_CASES = 6
MIN_SEALED_CASES = 4
MIN_TASK_GAIN = 0.15
MIN_PAIRED_WINS = 5
MIN_ABLATION_REMOVAL = 0.10
ROOT_KEYS = {
    "schema", "source", "actors", "splits", "decision", "outcome", "accounting",
    "headroom", "authorization",
}
SOURCE_KEYS = {
    "dataset_id", "title", "landing_page_url", "license_id", "license_url",
    "terms_snapshot_sha256", "archive_urls", "archive_sha256", "archive_bytes",
    "manifest_sha256",
}
ACTOR_KEYS = {
    "native_actor_count", "actor_id_field", "native_actor_ids", "shared_chronology",
    "action_owners_are_measurement_nodes", "homogeneous_constrained_nodes", "topology",
}
TOPOLOGY_KEYS = {"provenance", "directed", "time_varying", "snapshot_before_action"}
SPLIT_KEYS = {
    "timestamp_field", "group_id_field", "reset_id_field", "train_case_count",
    "sealed_case_count", "group_disjoint", "sealed_outcomes_unopened",
}
DECISION_KEYS = {
    "action_field", "commit_time_field", "outcome_time_field",
    "observations_available_at_commit", "source_native_action", "action_precedes_outcome",
    "node_local_or_paid_prior_only", "no_current_global_truth", "no_future_outcome",
    "no_realized_delivery",
}
OUTCOME_KEYS = {
    "task_target_fields", "task_truth_action_independent", "downstream_consequence_observed",
    "alternative_outcome_basis", "propensity_field", "matched_collaboration_intervention",
}
ACCOUNTING_KEYS = {*ACCOUNTING_AXES, "modeled_boundary_explicit"}
HEADROOM_KEYS = {
    "status", "teacher_same_information", "task_gain_fraction", "paired_task_wins",
    "resource_noninferior_every_case", "ablation_gain_removed_fraction",
}
AUTHORIZATION_KEYS = {"headroom_diagnostic", "learner", "hardware"}


@dataclass(frozen=True)
class SourceAdmission:
    source_headroom_ready: bool
    learner_ready: bool
    hardware_ready: bool
    issues: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_headroom_ready": self.source_headroom_ready,
            "learner_ready": self.learner_ready,
            "hardware_ready": self.hardware_ready,
            "issues": list(self.issues),
        }


def _mapping(value: Any, name: str, issues: list[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        issues.append(f"{name} must be an object")
        return {}
    return value


def _exact_keys(
    row: Mapping[str, Any], expected: set[str], scope: str, issues: list[str]
) -> None:
    missing = sorted(expected - set(row))
    extra = sorted(set(row) - expected)
    if missing:
        issues.append(f"{scope} missing required fields: {missing}")
    if extra:
        issues.append(f"{scope} has unsupported fields: {extra}")


def _nonempty(row: Mapping[str, Any], key: str, issues: list[str], scope: str) -> None:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        issues.append(f"{scope}.{key} must be a nonempty string")


def _boolean(row: Mapping[str, Any], key: str, issues: list[str], scope: str) -> None:
    if not isinstance(row.get(key), bool):
        issues.append(f"{scope}.{key} must be boolean")


def _string_list(value: Any, scope: str, issues: list[str]) -> None:
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(item, str) or not item.strip() for item in value)
        or len(set(value)) != len(value)
    ):
        issues.append(f"{scope} must be a nonempty unique string list")


def _finite_number(value: Any) -> bool:
    return type(value) in {int, float} and math.isfinite(float(value))


def _true(row: Mapping[str, Any], key: str, issues: list[str], scope: str) -> None:
    if row.get(key) is not True:
        issues.append(f"{scope}.{key} must be true")


def _sha(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")


def _source_issues(spec: Mapping[str, Any]) -> list[str]:
    issues: list[str] = []
    _exact_keys(spec, ROOT_KEYS, "root", issues)
    if spec.get("schema") != SCHEMA_ID:
        issues.append(f"schema must be {SCHEMA_ID}")

    source = _mapping(spec.get("source"), "source", issues)
    _exact_keys(source, SOURCE_KEYS, "source", issues)
    for key in ("title", "landing_page_url", "license_id", "license_url"):
        _nonempty(source, key, issues, "source")
    dataset_id = source.get("dataset_id")
    if not isinstance(dataset_id, str) or re.fullmatch(r"[a-z0-9][a-z0-9_]+", dataset_id) is None:
        issues.append("source.dataset_id must be lowercase snake_case")
    for key in ("landing_page_url", "license_url"):
        if isinstance(source.get(key), str) and not source[key].startswith("https://"):
            issues.append(f"source.{key} must use https")
    for key in ("terms_snapshot_sha256", "archive_sha256", "manifest_sha256"):
        if not _sha(source.get(key)):
            issues.append(f"source.{key} must be a lowercase SHA-256")
    if not isinstance(source.get("archive_bytes"), int) or source.get("archive_bytes", 0) <= 0:
        issues.append("source.archive_bytes must be positive")
    if not source.get("license_id") or not source.get("license_url"):
        issues.append("source license identity and URL must be frozen")
    archive_urls = source.get("archive_urls")
    if (
        not isinstance(archive_urls, list)
        or not archive_urls
        or len(set(archive_urls)) != len(archive_urls)
        or any(not isinstance(url, str) or not url.startswith("https://") for url in archive_urls)
    ):
        issues.append("source.archive_urls must be a nonempty unique HTTPS list")

    actors = _mapping(spec.get("actors"), "actors", issues)
    _exact_keys(actors, ACTOR_KEYS, "actors", issues)
    _nonempty(actors, "actor_id_field", issues, "actors")
    if not isinstance(actors.get("native_actor_count"), int) or actors.get("native_actor_count", 0) < 2:
        issues.append("actors.native_actor_count must be at least two")
    for key in (
        "native_actor_ids",
        "shared_chronology",
        "action_owners_are_measurement_nodes",
        "homogeneous_constrained_nodes",
    ):
        _boolean(actors, key, issues, "actors")
        _true(actors, key, issues, "actors")
    topology = _mapping(actors.get("topology"), "actors.topology", issues)
    _exact_keys(topology, TOPOLOGY_KEYS, "actors.topology", issues)
    if topology.get("provenance") not in {"source_native", "synthetic"}:
        issues.append("actors.topology.provenance must be source_native or synthetic")
    for key in ("directed", "time_varying", "snapshot_before_action"):
        _boolean(topology, key, issues, "actors.topology")
    _true(topology, "snapshot_before_action", issues, "actors.topology")

    splits = _mapping(spec.get("splits"), "splits", issues)
    _exact_keys(splits, SPLIT_KEYS, "splits", issues)
    for key in ("timestamp_field", "group_id_field", "reset_id_field"):
        _nonempty(splits, key, issues, "splits")
    if type(splits.get("train_case_count")) is not int or splits.get("train_case_count", 0) < MIN_TRAIN_CASES:
        issues.append(f"splits.train_case_count must be at least {MIN_TRAIN_CASES}")
    if type(splits.get("sealed_case_count")) is not int or splits.get("sealed_case_count", 0) < MIN_SEALED_CASES:
        issues.append(f"splits.sealed_case_count must be at least {MIN_SEALED_CASES}")
    for key in ("group_disjoint", "sealed_outcomes_unopened"):
        _boolean(splits, key, issues, "splits")
    _true(splits, "group_disjoint", issues, "splits")
    _true(splits, "sealed_outcomes_unopened", issues, "splits")

    decision = _mapping(spec.get("decision"), "decision", issues)
    _exact_keys(decision, DECISION_KEYS, "decision", issues)
    for key in ("action_field", "commit_time_field", "outcome_time_field"):
        _nonempty(decision, key, issues, "decision")
    for key in (
        "source_native_action",
        "action_precedes_outcome",
        "node_local_or_paid_prior_only",
        "no_current_global_truth",
        "no_future_outcome",
        "no_realized_delivery",
    ):
        _boolean(decision, key, issues, "decision")
        _true(decision, key, issues, "decision")
    _string_list(
        decision.get("observations_available_at_commit"),
        "decision.observations_available_at_commit",
        issues,
    )

    outcome = _mapping(spec.get("outcome"), "outcome", issues)
    _exact_keys(outcome, OUTCOME_KEYS, "outcome", issues)
    _string_list(outcome.get("task_target_fields"), "outcome.task_target_fields", issues)
    for key in (
        "task_truth_action_independent", "downstream_consequence_observed",
        "matched_collaboration_intervention",
    ):
        _boolean(outcome, key, issues, "outcome")
    _true(outcome, "task_truth_action_independent", issues, "outcome")
    _true(outcome, "downstream_consequence_observed", issues, "outcome")
    _true(outcome, "matched_collaboration_intervention", issues, "outcome")
    basis = outcome.get("alternative_outcome_basis")
    if basis not in {"randomized_logged_policy", "exact_replay"}:
        issues.append("outcome.alternative_outcome_basis must identify counterfactual support")
    if basis == "randomized_logged_policy" and not outcome.get("propensity_field"):
        issues.append("outcome.propensity_field is required for a randomized logged policy")
    if outcome.get("propensity_field") is not None:
        _nonempty(outcome, "propensity_field", issues, "outcome")

    accounting = _mapping(spec.get("accounting"), "accounting", issues)
    _exact_keys(accounting, ACCOUNTING_KEYS, "accounting", issues)
    for axis in ACCOUNTING_AXES:
        if accounting.get(axis) not in {"source_native", "explicitly_modeled"}:
            issues.append(f"accounting.{axis} must be source_native or explicitly_modeled")
    _boolean(accounting, "modeled_boundary_explicit", issues, "accounting")
    _true(accounting, "modeled_boundary_explicit", issues, "accounting")

    headroom = _mapping(spec.get("headroom"), "headroom", issues)
    _exact_keys(headroom, HEADROOM_KEYS, "headroom", issues)
    if headroom.get("status") not in {"not_run", "pass", "fail"}:
        issues.append("headroom.status must be not_run, pass, or fail")
    for key in ("teacher_same_information", "resource_noninferior_every_case"):
        _boolean(headroom, key, issues, "headroom")
    for key in ("task_gain_fraction", "ablation_gain_removed_fraction"):
        value = headroom.get(key)
        if value is not None and not _finite_number(value):
            issues.append(f"headroom.{key} must be finite or null")
    wins = headroom.get("paired_task_wins")
    if wins is not None and (type(wins) is not int or wins < 0):
        issues.append("headroom.paired_task_wins must be a nonnegative integer or null")

    authorization = _mapping(spec.get("authorization"), "authorization", issues)
    _exact_keys(authorization, AUTHORIZATION_KEYS, "authorization", issues)
    for key in AUTHORIZATION_KEYS:
        _boolean(authorization, key, issues, "authorization")
    return issues


def evaluate_source_spec(spec: Mapping[str, Any]) -> SourceAdmission:
    issues = _source_issues(spec)
    base_source_ready = not issues
    headroom = spec.get("headroom") if isinstance(spec.get("headroom"), Mapping) else {}
    authorization = (
        spec.get("authorization") if isinstance(spec.get("authorization"), Mapping) else {}
    )

    if bool(authorization.get("headroom_diagnostic")) != base_source_ready:
        issues.append("authorization.headroom_diagnostic must equal source readiness")
    source_ready = base_source_ready and authorization.get("headroom_diagnostic") is True

    learner_checks = (
        source_ready,
        headroom.get("status") == "pass",
        headroom.get("teacher_same_information") is True,
        _finite_number(headroom.get("task_gain_fraction"))
        and headroom["task_gain_fraction"] >= MIN_TASK_GAIN,
        type(headroom.get("paired_task_wins")) is int
        and headroom["paired_task_wins"] >= MIN_PAIRED_WINS,
        headroom.get("resource_noninferior_every_case") is True,
        _finite_number(headroom.get("ablation_gain_removed_fraction"))
        and headroom["ablation_gain_removed_fraction"] >= MIN_ABLATION_REMOVAL,
    )
    learner_ready = all(learner_checks)
    if bool(authorization.get("learner")) != learner_ready:
        issues.append("authorization.learner must equal the frozen headroom gate")
    if authorization.get("hardware") is not False:
        issues.append("authorization.hardware must remain false at this admission stage")

    return SourceAdmission(
        source_headroom_ready=source_ready and not issues,
        learner_ready=learner_ready,
        hardware_ready=False,
        issues=tuple(issues),
    )


def load_and_evaluate_source_spec(path: str | Path) -> SourceAdmission:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        return SourceAdmission(False, False, False, ("spec root must be an object",))
    return evaluate_source_spec(payload)
