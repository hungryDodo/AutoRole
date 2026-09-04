"""Frozen configuration loader for the Intel route/feedback root-cause matrix."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
import hashlib
import json
from pathlib import Path

import yaml

from autorole.data.intel_event_link_config import EXPECTED_NODE_ROSTER, RANGE_KEYS


DEFAULT_CONFIG = Path("configs/tasks/intel_event_load_feedback_frontier.yaml")
EXPECTED_CANONICAL_SHA256 = (
    "1d0afe802b26375128c5453a168bb6eec7af6c439a8b3dd269c6a50d5ddc7f67"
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


def _validate_config(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError("Intel load/feedback config must be a mapping")
    if canonical_config_sha256(value) != EXPECTED_CANONICAL_SHA256:
        raise ValueError("Intel load/feedback canonical config changed")
    if (
        value.get("schema") != "autorole.intel_event_load_feedback_frontier"
        or value.get("schema_version") != 1
        or value.get("id") != "intel_event_load_feedback_frontier_v1"
        or value.get("output_json")
        != "outputs/p1r_intel/intel_event_load_feedback_frontier_v1.json"
    ):
        raise ValueError("Intel load/feedback identity changed")
    source, task = value["source"], value["task"]
    if not isinstance(source, dict) or not isinstance(task, dict):
        raise ValueError("Intel load/feedback source or task changed")
    ranges = [tuple(source.get(key, ())) for key in RANGE_KEYS]
    if (
        any(
            len(bounds) != 2
            or datetime.fromisoformat(str(bounds[0]))
            >= datetime.fromisoformat(str(bounds[1]))
            for bounds in ranges
        )
        or any(ranges[index][1] > ranges[index + 1][0] for index in range(3))
        or tuple(task.get("expected_node_roster", ())) != EXPECTED_NODE_ROSTER
        or task.get("all_available_nodes_sense") is not True
        or task.get("missing_sensor_cell_emits_no_measurement_status_or_receipt")
        is not True
    ):
        raise ValueError("Intel load/feedback split or task changed")
    matrix, routing, transport = value["matrix"], value["routing"], value["transport"]
    if (
        int(matrix["expected_total_rows"]) != 204
        or int(matrix["reference_mechanisms"]) != 6
        or int(matrix["event_mechanisms"]) != 11
        or int(matrix["route_factors"]) != 3
        or tuple(routing["factors"])
        != (
            "minimum_total_etx_h4", "validation_rate_reliability35_load_h4",
            "unconstrained_load_h4_negative",
        )
        or tuple(routing["admission_routes"])
        != ("minimum_total_etx_h4", "validation_rate_reliability35_load_h4")
        or tuple(routing["load_tree_beam_widths"]) != (1024, 4096)
        or routing["optimizer"]
        != "deterministic_fixed_multibeam_best_completed_objective_not_global_optimum"
        or routing["reliability_constraint"]
        != "per_source_forward_and_reverse_one_retry_delivery_at_least_0.35_times_baseline_etx_h4"
        or float(routing["reliability_floor_ratio"]) != 0.35
        or transport["measurement_key_schema"]
        != "autorole.intel-aggregate-edge-frame-key.v2"
        or transport["receipt_key_schema"]
        != "autorole.intel-aggregate-edge-frame-key.v2"
        or transport["receipt_visible_to_source_no_earlier_than_next_ordinal"]
        is not True
    ):
        raise ValueError("Intel load/feedback matrix semantics changed")
    return value


def load_intel_event_load_feedback_config_bytes(raw: bytes) -> dict[str, object]:
    if not isinstance(raw, bytes):
        raise TypeError("Intel load/feedback config bytes must be bytes")
    try:
        value = _canonical(yaml.safe_load(raw.decode("utf-8")))
    except UnicodeDecodeError as exc:
        raise ValueError("Intel load/feedback config must be UTF-8") from exc
    return _validate_config(value)


def load_intel_event_load_feedback_config(
    path: str | Path = DEFAULT_CONFIG,
) -> dict[str, object]:
    return load_intel_event_load_feedback_config_bytes(Path(path).read_bytes())


__all__ = [
    "DEFAULT_CONFIG",
    "EXPECTED_CANONICAL_SHA256",
    "canonical_config_sha256",
    "load_intel_event_load_feedback_config",
    "load_intel_event_load_feedback_config_bytes",
]
