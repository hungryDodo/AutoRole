"""Exact candidate-action replay for the message-content intervention."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
import hashlib
import json
from typing import Sequence

from autorole.sim.causal_physical_episode_types import CausalEpisodeStepResult
from autorole.sim.episode_types import FastDecision, PowerIntent


@dataclass(frozen=True)
class ReplayStep:
    step: int
    intents: tuple[PowerIntent, ...]
    decisions: tuple[FastDecision, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "intents", tuple(self.intents))
        object.__setattr__(self, "decisions", tuple(self.decisions))
        if type(self.step) is not int or self.step < 0:
            raise ValueError("replay step must be a non-negative integer")
        if len(self.intents) != 20 or not all(
            isinstance(value, PowerIntent) for value in self.intents
        ):
            raise ValueError("replay step requires exactly twenty PowerIntent rows")
        if len(self.decisions) != 20 or not all(
            isinstance(value, FastDecision) for value in self.decisions
        ):
            raise ValueError("replay step requires exactly twenty FastDecision rows")


@dataclass(frozen=True)
class PaidActionReplay:
    """Immutable target trace bound to one authorized contract and case."""

    contract_sha256: str
    case_id: str
    steps: tuple[ReplayStep, ...]
    source_arm: str = field(init=False, default="paid_h3_persistent")

    def __post_init__(self) -> None:
        object.__setattr__(self, "steps", tuple(self.steps))
        if (
            len(self.contract_sha256) != 64
            or any(value not in "0123456789abcdef" for value in self.contract_sha256)
            or not self.case_id.startswith("admission_")
        ):
            raise ValueError("replay identity is malformed")
        if len(self.steps) != 64 or tuple(row.step for row in self.steps) != tuple(range(64)):
            raise ValueError("replay must contain the exact consecutive 64-step roster")

    def require_binding(self, contract_sha256: str, case_id: str) -> None:
        if self.contract_sha256 != contract_sha256 or self.case_id != case_id:
            raise ValueError("action replay differs from the authorized contract/case")

    @property
    def sha256(self) -> str:
        return action_trace_sha256(self.steps)


def action_trace_sha256(steps: Sequence[ReplayStep]) -> str:
    rows = tuple(steps)
    if len(rows) != 64 or tuple(row.step for row in rows) != tuple(range(64)):
        raise ValueError("action trace requires the exact consecutive 64-step roster")
    return _sha256(rows)


def transport_trace_sha256(
    results: Sequence[CausalEpisodeStepResult],
) -> str:
    """Hash retry-inclusive physical outcomes, packet IDs, timing, and payloads."""

    rows = tuple(results)
    if len(rows) != 64 or tuple(row.step for row in rows) != tuple(range(64)):
        raise ValueError("transport trace requires the exact consecutive 64-step roster")
    return _sha256(tuple(row.batch for row in rows))


def assert_no_message_replay_equivalence(
    target: dict[str, object], intervention: dict[str, object],
) -> None:
    """Fail closed unless only decoder-visible delivered content may differ."""

    if target.get("arm") != "paid_h3_persistent" or intervention.get("arm") != "no_messages":
        raise ValueError("replay audit requires target and no_messages results")
    for name in (
        "case_id", "episode_manifest", "action_trace_sha256",
        "transport_trace_sha256", "accounting",
    ):
        if target.get(name) != intervention.get(name):
            raise ValueError(f"no_messages changed replay-locked {name}")


def _sha256(value: object) -> str:
    encoded = json.dumps(
        _canonicalize(value), sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _canonicalize(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return {
            row.name: _canonicalize(getattr(value, row.name)) for row in fields(value)
        }
    if isinstance(value, bytes):
        return {"bytes_hex": value.hex()}
    if isinstance(value, dict):
        return {str(key): _canonicalize(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_canonicalize(item) for item in value]
    if isinstance(value, (set, frozenset)):
        rows = [_canonicalize(item) for item in value]
        return sorted(rows, key=lambda item: json.dumps(item, sort_keys=True))
    if value is None or type(value) in (bool, int, float, str):
        return value
    raise TypeError(f"cannot canonically encode replay value {type(value).__name__}")


__all__ = [
    "PaidActionReplay", "ReplayStep", "action_trace_sha256",
    "assert_no_message_replay_equivalence", "transport_trace_sha256",
]
