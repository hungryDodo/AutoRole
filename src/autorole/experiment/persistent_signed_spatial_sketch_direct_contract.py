"""Exact train-only policy constants for the direct spatial-sketch screen."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


STATIC_REPORTER_SETS: tuple[tuple[int, ...], ...] = (
    (1, 2, 3, 4),
    (5, 6, 7, 8),
    (9, 10, 11, 12),
    (13, 14, 15, 16),
    (1, 17, 18, 19),
)

_INTEGER_FIELDS = (
    "cadence_steps",
    "reporter_quota",
    "probe_stride",
    "control_payload_bytes",
    "matched_direct_delta_q7",
    "legal_current_delta_q7",
    "legal_refresh_age_steps",
    "legal_minimum_attempt_gap_steps",
    "legal_attempt_cap",
)
_TEXT_FIELDS = (
    "candidate_acquisition",
    "matched_direct_control",
    "static_control",
    "periodic_control",
    "legal_control",
    "sink_control",
    "power_affordability",
    "resource_envelope",
    "primitive_formulas",
)


@dataclass(frozen=True)
class DirectScreenProtocol:
    cadence_steps: int
    reporter_quota: int
    probe_stride: int
    control_payload_bytes: int
    matched_direct_delta_q7: int
    legal_current_delta_q7: int
    legal_refresh_age_steps: int
    legal_minimum_attempt_gap_steps: int
    legal_attempt_cap: int
    static_candidate_reporters: tuple[tuple[int, ...], ...]


def _integer(value: object, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def parse_direct_screen_protocol(value: object) -> DirectScreenProtocol:
    if not isinstance(value, dict) or any(type(key) is not str for key in value):
        raise ValueError("direct_screen_protocol must be a JSON object")
    expected = set(_INTEGER_FIELDS + _TEXT_FIELDS + ("static_candidate_reporters",))
    if set(value) != expected:
        raise ValueError("direct_screen_protocol keys differ from the frozen schema")
    for field in _TEXT_FIELDS:
        if type(value[field]) is not str or not value[field]:
            raise ValueError(f"direct_screen_protocol.{field} must be nonempty text")
    raw_static = value["static_candidate_reporters"]
    if not isinstance(raw_static, list) or any(not isinstance(row, list) for row in raw_static):
        raise ValueError("static_candidate_reporters must be an array of arrays")
    static = tuple(tuple(row) for row in raw_static)
    if static != STATIC_REPORTER_SETS:
        raise ValueError("static reporter grid differs from the frozen five sets")
    if any(any(type(node) is not int for node in row) for row in static):
        raise ValueError("static reporter ids must be integers")
    numbers = {
        field: _integer(value[field], f"direct_screen_protocol.{field}", 1)
        for field in _INTEGER_FIELDS
    }
    exact = (
        numbers["cadence_steps"],
        numbers["reporter_quota"],
        numbers["probe_stride"],
        numbers["control_payload_bytes"],
        numbers["matched_direct_delta_q7"],
        numbers["legal_current_delta_q7"],
        numbers["legal_refresh_age_steps"],
        numbers["legal_minimum_attempt_gap_steps"],
        numbers["legal_attempt_cap"],
    )
    if exact != (8, 4, 5, 1, 12, 31, 12, 6, 6):
        raise ValueError("direct-screen policy constants differ from the frozen values")
    return DirectScreenProtocol(
        **numbers,
        static_candidate_reporters=static,
    )


__all__ = [
    "DirectScreenProtocol",
    "STATIC_REPORTER_SETS",
    "parse_direct_screen_protocol",
]
