"""Model registry for Phase 2 experiments."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch.nn as nn


@dataclass(frozen=True)
class ModelInfo:
    name: str
    model_cls: type[nn.Module]
    num_params: int  # 0 means "unknown until instantiated"
    macs: int
    input_channels: List[str]


_REGISTERED: Dict[str, ModelInfo] = {}


def register_model(
    name: str,
    model_cls: type[nn.Module],
    *,
    num_params: int = 0,
    macs: int = 0,
    input_channels: List[str] = None,
) -> None:
    """Register a model class with optional static param count.

    num_params=0 means params are unknown until model is instantiated.
    """
    _REGISTERED[name] = ModelInfo(
        name=name,
        model_cls=model_cls,
        num_params=num_params,
        macs=macs,
        input_channels=input_channels or [],
    )


def get_model_info(name: str) -> ModelInfo:
    if name not in _REGISTERED:
        raise ValueError(f"Unknown model '{name}'. Available: {list(_REGISTERED.keys())}")
    return _REGISTERED[name]


def list_models() -> List[str]:
    return sorted(_REGISTERED.keys())
