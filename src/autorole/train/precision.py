from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Dict

import torch


@dataclass(frozen=True)
class TrainingPrecision:
    requested: str
    effective: str
    use_amp: bool

    def autocast(self):
        if not self.use_amp:
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=torch.float16)

    def scaler(self):
        return torch.amp.GradScaler("cuda", enabled=self.use_amp)


def resolve_training_precision(cfg: Dict, device: str | torch.device) -> TrainingPrecision:
    requested = str(cfg.get("training", {}).get("precision", "fp32"))
    if requested not in {"fp32", "amp_fp16"}:
        raise ValueError(f"unknown training precision: {requested}")
    device_type = torch.device(device).type
    use_amp = requested == "amp_fp16" and device_type == "cuda"
    return TrainingPrecision(
        requested=requested,
        effective="amp_fp16" if use_amp else "fp32",
        use_amp=use_amp,
    )


__all__ = ["TrainingPrecision", "resolve_training_precision"]
