"""Versioned authorization boundary for the reviewed N0 follow-up."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Final, Mapping

from autorole.train.n0_uci_optimization_followup import (
    CONFIG_PATH,
    PROJECT_ROOT,
    _run_followup,
    _read_pinned,
    _strict_json,
    canonical_bytes,
    load_config,
    source_manifest,
    validate_config,
)


AUTHORIZED_CONFIG_PATH: Final = PROJECT_ROOT / "configs/experiments/n0_uci_optimization_followup_authorized_v1.json"
AUTHORIZATION_BASIS_PATH: Final = PROJECT_ROOT / "docs/planning/n0_uci_optimization_followup_authorization_v1.json"
EXPECTED_AUTHORIZATION_BASIS_SHA256: Final = "aa192e651832298d7162967556d7b239ea184971661908ccecc4a33b260e5aaa"
EXPECTED_AUTHORIZED_RAW_SHA256: Final = "fe18648f26cf1081890f79ab2af798b679985c8cb660952a3e4ef304c4cb8ad4"
EXPECTED_AUTHORIZED_SEMANTIC_SHA256: Final = "694f09156d3b6d9934621df35a7b8112b990167881b9a50c411bac38ea0e144d"


def _leaf_differences(left: object, right: object, path: tuple[str, ...] = ()) -> list[tuple[tuple[str, ...], object, object]]:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        if set(left) != set(right):
            return [(path, left, right)]
        result = []
        for key in sorted(left):
            result.extend(_leaf_differences(left[key], right[key], (*path, str(key))))
        return result
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return [(path, left, right)]
        result = []
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            result.extend(_leaf_differences(a, b, (*path, str(index))))
        return result
    return [] if type(left) is type(right) and left == right else [(path, left, right)]


def load_authorized_config(path: Path | str = AUTHORIZED_CONFIG_PATH) -> dict[str, Any]:
    _read_pinned(
        AUTHORIZATION_BASIS_PATH, EXPECTED_AUTHORIZATION_BASIS_SHA256,
        "N0 follow-up authorization basis",
    )
    candidate = Path(path)
    if candidate.is_symlink() or candidate.resolve() != AUTHORIZED_CONFIG_PATH.resolve():
        raise ValueError("authorized config must use its canonical non-symlink path")
    try:
        raw = candidate.read_bytes()
    except OSError as error:
        raise ValueError("authorized config is unavailable") from error
    authorized = _strict_json(raw, "authorized follow-up config")
    if (
        sha256(raw).hexdigest() != EXPECTED_AUTHORIZED_RAW_SHA256
        or sha256(canonical_bytes(authorized)).hexdigest() != EXPECTED_AUTHORIZED_SEMANTIC_SHA256
    ):
        raise ValueError("authorized config identity changed")
    design = load_config(CONFIG_PATH)
    differences = _leaf_differences(design, authorized)
    if differences != [(('execution', 'execute_authorized'), False, True)]:
        raise ValueError("authorized config changed more than the one approved execution leaf")
    normalized = json.loads(json.dumps(authorized))
    normalized["execution"]["execute_authorized"] = False
    validate_config(normalized)
    return json.loads(json.dumps(authorized))


def build_authorized_plan() -> dict[str, Any]:
    config = load_authorized_config()
    source = source_manifest()
    return {
        "schema": "autorole.n0-uci-optimization-capacity-followup.authorization-plan",
        "experiment_id": config["experiment_id"], "execution_authorized": True,
        "training_executed": False, "output_created": False,
        "design_config_raw_sha256": sha256(CONFIG_PATH.read_bytes()).hexdigest(),
        "design_config_semantic_sha256": sha256(canonical_bytes(load_config())).hexdigest(),
        "authorized_config_raw_sha256": EXPECTED_AUTHORIZED_RAW_SHA256,
        "authorized_config_semantic_sha256": EXPECTED_AUTHORIZED_SEMANTIC_SHA256,
        "authorization_basis_sha256": EXPECTED_AUTHORIZATION_BASIS_SHA256,
        "source_closure": source,
        "source_closure_sha256": sha256(canonical_bytes(source)).hexdigest(),
    }


def execute_authorized_followup() -> dict[str, Any]:
    config = load_authorized_config()
    if config["execution"]["execute_authorized"] is not True:
        raise PermissionError("versioned N0 follow-up authorization is absent")
    return _run_followup(config)


__all__ = [
    "AUTHORIZED_CONFIG_PATH", "AUTHORIZATION_BASIS_PATH",
    "EXPECTED_AUTHORIZATION_BASIS_SHA256", "EXPECTED_AUTHORIZED_RAW_SHA256",
    "EXPECTED_AUTHORIZED_SEMANTIC_SHA256", "build_authorized_plan",
    "execute_authorized_followup", "load_authorized_config",
]
