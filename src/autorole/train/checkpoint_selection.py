"""Validation-only model-state selection for staged training."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import torch


CHECKPOINT_SELECTIONS = ("final", "best_val")


@dataclass
class ValidationStateSelector:
    """Keep the earliest best validation state without consulting test data."""

    protocol: str
    metric: str
    direction: str
    best_epoch: int | None = None
    best_value: float | None = None
    _state: dict[str, torch.Tensor] | None = field(default=None, repr=False)

    @classmethod
    def create(cls, protocol: str, task_mode: str) -> "ValidationStateSelector":
        if protocol not in CHECKPOINT_SELECTIONS:
            raise ValueError(
                f"checkpoint selection must be one of {CHECKPOINT_SELECTIONS}, got {protocol!r}"
            )
        if task_mode not in {"classification", "regression"}:
            raise ValueError(f"unsupported task mode for checkpoint selection: {task_mode!r}")
        metric = "auprc" if task_mode == "classification" else "mae"
        direction = "max" if task_mode == "classification" else "min"
        return cls(protocol=protocol, metric=metric, direction=direction)

    @property
    def enabled(self) -> bool:
        return self.protocol == "best_val"

    def consider(self, model: torch.nn.Module, epoch: int, value: float) -> bool:
        if not self.enabled:
            return False
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("validation checkpoint metric must be finite")
        improves = self.best_value is None or (
            value > self.best_value if self.direction == "max" else value < self.best_value
        )
        if not improves:
            return False
        self.best_epoch = int(epoch)
        self.best_value = value
        self._state = {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        }
        return True

    def restore(self, model: torch.nn.Module) -> None:
        if not self.enabled:
            return
        if self._state is None:
            raise RuntimeError("best-validation selection observed no model states")
        model.load_state_dict(self._state, strict=True)

    def metadata(self, final_epoch: int) -> dict[str, object]:
        if not self.enabled:
            return {
                "protocol": "final",
                "metric": None,
                "direction": None,
                "selected_epoch": int(final_epoch),
                "selected_value": None,
            }
        if self.best_epoch is None or self.best_value is None:
            raise RuntimeError("best-validation selection has no selected epoch")
        return {
            "protocol": "best_val",
            "metric": self.metric,
            "direction": self.direction,
            "selected_epoch": self.best_epoch,
            "selected_value": self.best_value,
        }


__all__ = ["CHECKPOINT_SELECTIONS", "ValidationStateSelector"]
