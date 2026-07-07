from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Dict


class Role(IntEnum):
    SLEEP = 0
    SENTINEL = 1
    SCOUT = 2
    RELAY = 3
    REPORTER = 4


@dataclass(frozen=True)
class RoleBehavior:
    sample_period: int
    infer_period: int
    rx_window_ms: float
    tx_prob: float
    payload_bytes: int


def load_role_behaviors(cfg: Dict) -> Dict[Role, RoleBehavior]:
    out = {}
    for name, params in cfg["roles"]["behavior"].items():
        out[Role[name]] = RoleBehavior(**params)
    return out


def role_name(role_id: int) -> str:
    try:
        return Role(int(role_id)).name
    except Exception:
        return f"UNKNOWN({role_id})"
