"""Frozen paid current-local legal control and per-node attempt regulator."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LegalAttemptStatus:
    node_id: int
    attempts: int
    last_attempt_step: int | None

    def __post_init__(self) -> None:
        if type(self.node_id) is not int or self.node_id < 0:
            raise ValueError("legal status node_id must be non-negative")
        if type(self.attempts) is not int or self.attempts < 0:
            raise ValueError("legal status attempts must be non-negative")
        if self.last_attempt_step is not None and (
            type(self.last_attempt_step) is not int or self.last_attempt_step < 0
        ):
            raise ValueError("last_attempt_step must be non-negative or None")
        if (self.attempts == 0) != (self.last_attempt_step is None):
            raise ValueError("attempt count and last step must become present together")


class LegalAttemptRegulator:
    """Episode-owned action budget; it stores no sample or delivery outcome."""

    __slots__ = ("__attempts", "__last_steps", "node_count")

    def __init__(self, node_count: int) -> None:
        if type(node_count) is not int or node_count < 1:
            raise ValueError("node_count must be positive")
        self.node_count = node_count
        self.__attempts = [0] * node_count
        self.__last_steps: list[int | None] = [None] * node_count

    def status(self, node: int) -> LegalAttemptStatus:
        if type(node) is not int or not 0 <= node < self.node_count:
            raise ValueError("node is outside the attempt regulator")
        return LegalAttemptStatus(
            node, self.__attempts[node], self.__last_steps[node]
        )

    def record(self, node: int, step: int, *, gap: int, cap: int) -> None:
        status = self.status(node)
        if not legal_attempt_allowed(status, step=step, gap=gap, cap=cap):
            raise RuntimeError("legal control attempted outside its gap/cap regulator")
        self.__attempts[node] += 1
        self.__last_steps[node] = step


def legal_attempt_allowed(
    status: LegalAttemptStatus, *, step: int, gap: int, cap: int
) -> bool:
    if not isinstance(status, LegalAttemptStatus):
        raise TypeError("status must be LegalAttemptStatus")
    if type(step) is not int or step < 0 or type(gap) is not int or gap < 1:
        raise ValueError("step and gap are invalid")
    if type(cap) is not int or cap < 1:
        raise ValueError("cap must be positive")
    return status.attempts < cap and (
        status.last_attempt_step is None
        or step - status.last_attempt_step >= gap
    )


def legal_current_trigger(
    *,
    sample_q7: int,
    prior_attempt_q7: int | None,
    step: int,
    status: LegalAttemptStatus,
    delta_q7: int,
    refresh_age_steps: int,
    minimum_gap_steps: int,
    attempt_cap: int,
) -> bool:
    """Use only the node's paid current sample plus its own prior attempt state."""

    if type(sample_q7) is not int or not -127 <= sample_q7 <= 127:
        raise ValueError("sample_q7 must be signed Q7")
    if prior_attempt_q7 is not None and (
        type(prior_attempt_q7) is not int or not -127 <= prior_attempt_q7 <= 127
    ):
        raise ValueError("prior_attempt_q7 must be signed Q7 or None")
    if type(delta_q7) is not int or delta_q7 < 1:
        raise ValueError("delta_q7 must be positive")
    if type(refresh_age_steps) is not int or refresh_age_steps < 1:
        raise ValueError("refresh_age_steps must be positive")
    if not legal_attempt_allowed(
        status, step=step, gap=minimum_gap_steps, cap=attempt_cap
    ):
        return False
    return (
        prior_attempt_q7 is None
        or abs(sample_q7 - prior_attempt_q7) >= delta_q7
        or (
            status.last_attempt_step is not None
            and step - status.last_attempt_step >= refresh_age_steps
        )
    )


__all__ = [
    "LegalAttemptRegulator", "LegalAttemptStatus", "legal_attempt_allowed",
    "legal_current_trigger",
]
