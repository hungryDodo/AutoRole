"""Deployable contract for role-gated message and task head execution."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping


@dataclass(frozen=True)
class ConditionalHeadExecution:
    """Stateful deployment policy controlled by continuous Q8 rate gates.

    Each enabled head accumulates its Q8 gate as credit and runs when credit
    reaches 255. This preserves the same continuous duty-cycle meaning used by
    the simulator: 0 never runs, 255 always runs, and 128 runs approximately
    every other inference. Skips retain the previous value and expose a
    separate validity bit; a cached value is never presented as a fresh task.
    """

    mode: str = "disabled"
    credit_denominator_q8: int = 255
    message_off_output: str = "retain_previous"
    task_off_output: str = "retain_previous"

    def __post_init__(self) -> None:
        if self.mode not in {"disabled", "scheduled_duty_cycle"}:
            raise ValueError(
                "model.conditional_head_execution.mode must be disabled or "
                "scheduled_duty_cycle"
            )
        if self.credit_denominator_q8 != 255:
            raise ValueError("conditional head credit denominator must be exactly 255")
        if (
            self.message_off_output != "retain_previous"
            or self.task_off_output != "retain_previous"
        ):
            raise ValueError("conditional skipped heads must retain the previous output")

    @classmethod
    def disabled(cls) -> "ConditionalHeadExecution":
        return cls()

    @classmethod
    def from_config(cls, cfg: Mapping[str, object]) -> "ConditionalHeadExecution":
        model = cfg.get("model", {})
        if not isinstance(model, Mapping):
            raise ValueError("model config must be a mapping")
        raw = model.get("conditional_head_execution", {})
        if raw is None:
            raw = {}
        if not isinstance(raw, Mapping):
            raise ValueError("model.conditional_head_execution must be a mapping")
        contract = cls(
            mode=str(raw.get("mode", "disabled")),
            credit_denominator_q8=int(raw.get("credit_denominator_q8", 255)),
            message_off_output=str(
                raw.get("message_off_output", "retain_previous")
            ),
            task_off_output=str(raw.get("task_off_output", "retain_previous")),
        )
        role_mode = str(cfg.get("roles", {}).get("mode", "legacy_discrete"))
        if contract.enabled and role_mode != "continuous":
            raise ValueError("conditional head execution requires continuous role mode")
        quantization_mode = str(
            model.get("quantization", {}).get("mode", "float")
        )
        if contract.enabled and quantization_mode != "qat_q7":
            raise ValueError("conditional head execution requires a QAT-Q7 model")
        return contract

    @property
    def enabled(self) -> bool:
        return self.mode == "scheduled_duty_cycle"

    def as_dict(self) -> dict[str, int | str]:
        return asdict(self)


__all__ = ["ConditionalHeadExecution"]
