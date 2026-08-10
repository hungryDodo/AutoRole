"""One-shot S1/S2 execution wrapper for the frozen OPPORTUNITY selector gate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

from autorole.data.opportunity import load_opportunity_gate_data
from autorole.hardware.capacity_estimates import canonical_sha256
from autorole.train.opportunity_information_run import _train_runs
from autorole.train.opportunity_selector_contract import opportunity_selector_plan
from autorole.train.opportunity_selector_gate import run_opportunity_selector_gate


def _atomic_json(path: Path, payload: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise ValueError("OPPORTUNITY selector found stale staging evidence")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def execute_opportunity_selector_gate(contract: Mapping, provenance: Mapping) -> dict:
    """Execute the frozen train-domain gate once; never open S3 or S4."""

    plan = opportunity_selector_plan(contract, provenance)
    if plan.get("ready_to_execute") is not True or plan.get("authorized_subjects") != [1, 2]:
        raise ValueError("OPPORTUNITY selector plan is not authorized for S1/S2 execution")
    repository = Path(__file__).resolve().parents[3]
    result_path = (repository / str(plan["output"])).resolve()
    if result_path.exists():
        raise ValueError("OPPORTUNITY selector gate refuses to overwrite its result")

    data = load_opportunity_gate_data(phase="train_design")
    unbound = run_opportunity_selector_gate(_train_runs(data))
    if (
        unbound.get("schema") != "autorole.opportunity-selector-result.unbound.v1"
        or unbound.get("evidence_scope") != "in_memory_s1_s2_nested_oof_unbound"
        or unbound.get("scientific_flags", {}).get("s3_or_s4_opened") is not False
    ):
        raise ValueError("OPPORTUNITY selector core returned an unsupported evidence scope")
    if opportunity_selector_plan(contract, provenance) != plan:
        raise ValueError("OPPORTUNITY selector contract or source changed during execute")

    outcome = dict(unbound)
    outcome.pop("unbound_outcome", None)
    action = outcome.pop("unbound_scope_action")
    result = {
        **plan,
        **outcome,
        "schema": "autorole.opportunity-local-selector-result.v1",
        "evidence_scope": "contract_upstream_sources_and_s1_s2_nested_oof_bound",
        "execution_binding": {
            "subjects": [1, 2],
            "run_names": ["ADL1", "ADL2", "ADL3", "ADL4", "ADL5", "Drill"],
            "s3_reused": False,
            "s4_opened": False,
            "held_out_test_consulted": False,
        },
        "decision": action,
    }
    result["result_sha256"] = canonical_sha256(result)
    _atomic_json(result_path, result)
    return result


__all__ = ["execute_opportunity_selector_gate"]
