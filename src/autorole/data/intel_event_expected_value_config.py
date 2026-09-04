"""Frozen config loader for the Intel expected-value path-price frontier."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path

import yaml


DEFAULT_CONFIG = Path("configs/tasks/intel_event_expected_value_frontier.yaml")
EXPECTED_CANONICAL_SHA256 = (
    "e7a193cda41a9c47108ce08b736bd5a313cc20d76815511a0f628a9339b1d624"
)


def _canonical(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def canonical_config_sha256(value: Mapping[str, object]) -> str:
    raw = json.dumps(
        _canonical(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def _validate(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError("Intel expected-value config must be a mapping")
    if canonical_config_sha256(value) != EXPECTED_CANONICAL_SHA256:
        raise ValueError("Intel expected-value canonical config changed")
    if (
        value.get("schema") != "autorole.intel_event_expected_value_frontier"
        or value.get("schema_version") != 1
        or value.get("id") != "intel_event_expected_value_frontier_v1"
        or value.get("output_json")
        != "outputs/p1r_intel/intel_event_expected_value_frontier_v1.json"
    ):
        raise ValueError("Intel expected-value identity changed")
    parent = value.get("parent")
    outcomes = value.get("transport_outcomes")
    matrix = value.get("design_matrix")
    confirmation = value.get("confirmation")
    decision = value.get("decision")
    limits = value.get("limits")
    if not all(isinstance(row, dict) for row in (
        parent, outcomes, matrix, confirmation, decision, limits
    )):
        raise ValueError("Intel expected-value sections changed")
    design_seeds = tuple(outcomes.get("design_seeds", ()))
    confirm_seeds = tuple(outcomes.get("sealed_confirmation_seeds", ()))
    expected_references = (
        "periodic_k4__diagonal", "static_information_k4__diagonal",
        "static_diagonal_information_k4__diagonal",
    )
    expected_candidates = (
        "event_r20_base__diagonal", "event_r20_delivery_probability__diagonal",
        "event_r20_hotspot_price__diagonal",
        "event_r20_joint_expected_value__diagonal",
    )
    expected_negatives = (
        "event_r20_hotspot_token_bucket_negative__diagonal",
        "event_r20_attempt_h4_work_negative__diagonal",
        "periodic_k4__full_decoder_negative",
        "event_r20_base__full_decoder_negative",
    )
    if (
        len(design_seeds) != 8
        or len(confirm_seeds) != 8
        or len(set(design_seeds + confirm_seeds)) != 16
        or any(type(seed) is not int or seed <= 0 for seed in design_seeds + confirm_seeds)
        or tuple(matrix.get("references", ())) != expected_references
        or tuple(matrix.get("candidates", ())) != expected_candidates
        or tuple(matrix.get("negative_controls", ())) != expected_negatives
        or int(matrix.get("expected_design_rows", -1)) != 352
        or confirmation.get("primary_reference") != expected_references[0]
        or confirmation.get("primary_candidate") != expected_candidates[-1]
        or int(confirmation.get("expected_rows", -1)) != 32
        or confirmation.get("recipe_fixed_before_sealed_seed_outcomes") is not True
        or int(decision.get("minimum_seed_wins_of_8", -1)) != 6
        or int(limits.get("total_expected_rows", -1)) != 384
        or limits.get("consumed_task_data_only") is not True
    ):
        raise ValueError("Intel expected-value matrix or boundary changed")
    return value


def load_intel_event_expected_value_config_bytes(raw: bytes) -> dict[str, object]:
    if not isinstance(raw, bytes):
        raise TypeError("Intel expected-value config bytes must be bytes")
    try:
        value = _canonical(yaml.safe_load(raw.decode("utf-8")))
    except UnicodeDecodeError as exc:
        raise ValueError("Intel expected-value config must be UTF-8") from exc
    return _validate(value)


def load_intel_event_expected_value_config(
    path: str | Path = DEFAULT_CONFIG,
) -> dict[str, object]:
    return load_intel_event_expected_value_config_bytes(Path(path).read_bytes())


__all__ = [
    "DEFAULT_CONFIG",
    "EXPECTED_CANONICAL_SHA256",
    "canonical_config_sha256",
    "load_intel_event_expected_value_config",
    "load_intel_event_expected_value_config_bytes",
]
