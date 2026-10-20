from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable

import yaml


def canonical_config_value(value: object) -> object:
    """Preserve the existing config hash convention, including string fallbacks."""
    if isinstance(value, Mapping):
        return {str(key): canonical_config_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [canonical_config_value(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def exact_config_equal(actual: object, expected: object) -> bool:
    """Compare frozen config values without conflating bool, int or float."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            exact_config_equal(actual[key], item) for key, item in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            exact_config_equal(item, reference) for item, reference in zip(actual, expected)
        )
    return actual == expected


def _deep_update(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    out = deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_update(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent_ref = cfg.pop("include", None)
    if parent_ref:
        parent_cfg = load_config(path.parent / parent_ref)
        cfg = _deep_update(parent_cfg, cfg)
    return cfg


def apply_overrides(cfg: Dict[str, Any], overrides: Iterable[str]) -> Dict[str, Any]:
    out = deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must use key=value syntax, got {item!r}")
        key, raw = item.split("=", 1)
        value = yaml.safe_load(raw)
        cur = out
        parts = key.split(".")
        for part in parts[:-1]:
            cur = cur.setdefault(part, {})
        cur[parts[-1]] = value
    return out
