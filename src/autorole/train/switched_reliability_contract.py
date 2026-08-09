"""Immutable lifecycle for the controlled switched-reliability gate."""

from __future__ import annotations

from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
from typing import Mapping

import yaml

from autorole.hardware.capacity_estimates import canonical_sha256
from autorole.train.switched_reliability_gate import (
    FAIL_ACTION,
    PASS_ACTION,
    SwitchedReliabilityConfig,
    run_switched_reliability_gate,
)
from autorole.train.switched_reliability_model import TRANSFORMS
from autorole.utils.provenance import file_evidence


SCHEMA = "autorole.switched-reliability-gate"
PURPOSE = "frozen_switched_reliability_contract"
EXPECTED_CONTRACT_SHA256 = "a55dbf98381cf653d4980f2fa50443ed50468c8365d74096fc616f7877b1927f"
EXPECTED_TRANSFORM_SHA256 = "15633b1ff77f3b39fdfa4e3c30ca0576924523490e3e85856d8c0fefdc39b99d"
EXPECTED_SOURCE_SHA256 = {
    "switched_reliability_model.py": "b1908075d6409b212310dd8cccc1be47b855bb7e172d6d55bac87262f70e3e74",
    "switched_reliability_gate.py": "03ceb6cb6895c0fe2804ad3377c3cc40c53ee94b25e800f44ed286d4d8008330",
    "switched_reliability_reporting.py": "a871e3931088fc6ed09fea2486d885db0983dab974c5d5a32f4fba421c4e2482",
}
BOUND_ENTRYPOINTS = {
    "switched_reliability_contract.py": Path(__file__).resolve(),
    "run_switched_reliability_gate.py": (
        Path(__file__).resolve().parents[3] / "scripts" / "run_switched_reliability_gate.py"
    ),
}
EXPECTED_NUMERIC_DEPENDENCY_SHA256 = {
    "kaist_dropout_model.py": "a11344d02c1bf509db707e6f271af115a925e83ce6edeb29e50d0cc2ae2e01fe",
    "quant.py": "6db8025e8805835afa0fbced9eb54cbbabd6d0077582c4968d5f26c8aac6b437",
    "uv.lock": "899a6e2f840dbe607a4bf39a9ab302ddef0d8fa92d501ca0d5066ea195c5f07a",
}
NUMERIC_DEPENDENCY_PATHS = {
    "kaist_dropout_model.py": Path(__file__).resolve().parent / "kaist_dropout_model.py",
    "quant.py": Path(__file__).resolve().parents[1] / "models" / "quant.py",
    "uv.lock": Path(__file__).resolve().parents[3] / "uv.lock",
}


def _source_evidence() -> dict[str, dict]:
    directory = Path(__file__).resolve().parent
    evidence = {}
    for name, expected in EXPECTED_SOURCE_SHA256.items():
        row = file_evidence(directory / name, purpose="switched_reliability_result_logic")
        if row["sha256"] != expected:
            raise ValueError(f"switched-reliability source changed at {name}")
        evidence[name] = row
    for name, path in BOUND_ENTRYPOINTS.items():
        evidence[name] = file_evidence(
            path, purpose="switched_reliability_evidence_entrypoint"
        )
    for name, expected in EXPECTED_NUMERIC_DEPENDENCY_SHA256.items():
        row = file_evidence(
            NUMERIC_DEPENDENCY_PATHS[name],
            purpose="switched_reliability_numeric_dependency",
        )
        if row["sha256"] != expected:
            raise ValueError(f"switched-reliability numeric dependency changed at {name}")
        evidence[name] = row
    return evidence


def _resolve_config(contract: Mapping) -> SwitchedReliabilityConfig:
    if contract.get("schema") != SCHEMA or contract.get("version") != 1:
        raise ValueError("unsupported switched-reliability contract schema")
    if canonical_sha256(contract) != EXPECTED_CONTRACT_SHA256:
        raise ValueError("switched-reliability contract differs from frozen v1")
    if contract.get("exploratory") is not True or contract.get("paper_eligible") is not False:
        raise ValueError("switched-reliability gate must remain exploratory")
    if canonical_sha256(TRANSFORMS.tolist()) != EXPECTED_TRANSFORM_SHA256:
        raise ValueError("switched-reliability transforms changed")
    generator = contract.get("generator")
    gate = contract.get("gate")
    if not isinstance(generator, Mapping) or not isinstance(gate, Mapping):
        raise ValueError("switched-reliability contract sections are incomplete")
    if generator.get("transform_sha256") != EXPECTED_TRANSFORM_SHA256:
        raise ValueError("switched-reliability transform binding changed")
    if gate.get("on_pass") != PASS_ACTION or gate.get("on_failure") != FAIL_ACTION:
        raise ValueError("switched-reliability decision actions changed")
    config = SwitchedReliabilityConfig()
    config.validate()
    return config


def load_switched_reliability_contract(path: str | Path) -> tuple[dict, dict]:
    source = Path(path).resolve()
    contract = yaml.safe_load(source.read_bytes()) or {}
    if not isinstance(contract, Mapping):
        raise ValueError("switched-reliability contract must be a mapping")
    config = _resolve_config(contract)
    evidence = {
        **file_evidence(source, purpose=PURPOSE),
        "contract_sha256": canonical_sha256(contract),
        "resolved_config": config,
    }
    return dict(contract), evidence


def switched_reliability_plan(contract: Mapping, provenance: Mapping) -> dict:
    path = Path(str(provenance["path"]))
    current = yaml.safe_load(path.read_bytes()) or {}
    current_evidence = file_evidence(path, purpose=PURPOSE)
    if (
        current != contract
        or current_evidence["sha256"] != provenance.get("sha256")
        or canonical_sha256(contract) != provenance.get("contract_sha256")
    ):
        raise ValueError("switched-reliability contract changed after validation")
    config = _resolve_config(contract)
    if provenance.get("resolved_config") != config:
        raise ValueError("switched-reliability resolved config changed after validation")
    report = Path(str(contract["outputs"]["report"]))
    allowed = (Path.cwd() / "runs" / "synthetic_dynamicity" / "_exploratory").resolve()
    resolved = (Path.cwd() / report).resolve()
    if (
        report.is_absolute()
        or report.parts[:3] != ("runs", "synthetic_dynamicity", "_exploratory")
        or not resolved.is_relative_to(allowed)
    ):
        raise ValueError("switched-reliability output escapes exploratory directory")
    return {
        "schema": "autorole.switched-reliability-plan.v1",
        "contract": {
            **current_evidence,
            "contract_sha256": canonical_sha256(contract),
        },
        "config": asdict(config),
        "source_evidence": _source_evidence(),
        "numeric_runtime": {"numpy_version": version("numpy")},
        "description": {
            "nodes": 5,
            "train_episodes": len(config.train_episode_ids),
            "validation_episodes": len(config.validation_episode_ids),
            "validation_target_steps": len(config.validation_episode_ids) * 64,
            "rejected_design_spike_ids": list(range(32, 48)),
            "test_namespace_instantiated": False,
        },
        "output": str(report),
        "held_out_test_consulted": False,
    }


def execute_switched_reliability_gate(contract: Mapping, provenance: Mapping) -> dict:
    plan = switched_reliability_plan(contract, provenance)
    output = Path(plan["output"])
    if output.exists():
        raise ValueError("switched-reliability gate refuses to overwrite its report")
    unbound = run_switched_reliability_gate(_resolve_config(contract))
    if unbound.get("schema") != "autorole.switched-reliability-result.unbound.v1":
        raise ValueError("switched-reliability core returned an unsupported evidence scope")
    if canonical_sha256(yaml.safe_load(Path(provenance["path"]).read_bytes())) != EXPECTED_CONTRACT_SHA256:
        raise ValueError("switched-reliability contract changed during execution")
    if _source_evidence() != plan["source_evidence"]:
        raise ValueError("switched-reliability source changed during execution")
    result = dict(unbound)
    result.pop("unbound_outcome", None)
    result = {
        **plan,
        **result,
        "schema": "autorole.switched-reliability-result.v1",
        "evidence_scope": "contract_and_generator_bound",
        "generator_binding": {
            "contract_sha256": EXPECTED_CONTRACT_SHA256,
            "transform_sha256": EXPECTED_TRANSFORM_SHA256,
            "global_seed": plan["config"]["generator"]["global_seed"],
            "test_namespace_instantiated": False,
        },
        "decision": PASS_ACTION if result["passed"] else FAIL_ACTION,
    }
    result["result_sha256"] = canonical_sha256(result)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output)
    return result


__all__ = [
    "execute_switched_reliability_gate",
    "load_switched_reliability_contract",
    "switched_reliability_plan",
]
