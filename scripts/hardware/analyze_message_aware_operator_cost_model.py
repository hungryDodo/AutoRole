#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autorole.hardware.runtime_operator_cost_model import (  # noqa: E402
    DenseLayerSpec,
    OperatorSpec,
    ScheduleObservation,
    summarize_operator_cost_model_diagnostic,
)


FRONTIER_PATH = ROOT / "outputs/p1r_runtime/message_aware_runtime_batch4_frontier_v1.json"
FRONTIER_SHA256 = "c95abfc846b157db232479c75667dcabe6febcc2268c13253632f364aa3ae7ec"
VALIDATION_PATH = ROOT / "outputs/p1r_runtime/message_aware_runtime_schedule_rule_v1.json"
VALIDATION_SHA256 = "58feabaafffb896cf800958765f305e4394a30925c0b8f4dd4b93d2c521e2272"
DEFAULT_OUTPUT = ROOT / "outputs/p1r_runtime/message_aware_runtime_operator_cost_model_diagnostic_v1.json"


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant {value!r}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key {key!r}")
        value[key] = item
    return value


def _load_exact(path: Path, expected_sha256: str) -> tuple[dict[str, Any], bytes]:
    payload = path.read_bytes()
    if _sha256_bytes(payload) != expected_sha256:
        raise ValueError(f"retained input hash mismatch: {path}")
    value = json.loads(
        payload,
        parse_constant=_reject_constant,
        object_pairs_hook=_unique_object,
    )
    if not isinstance(value, dict):
        raise ValueError("retained input must be a JSON object")
    return value, payload


def _git_state() -> tuple[str, str]:
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    status = subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=ROOT,
        text=True,
    )
    return head, status


def _shape_map(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = payload.get("materialized_shapes")
    if not isinstance(rows, list) or len(rows) != 3:
        raise ValueError("frontier requires exactly three materialized shapes")
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("shape"), dict):
            raise ValueError("invalid materialized shape row")
        shape = row["shape"]
        label = shape.get("label")
        if not isinstance(label, str) or label in result:
            raise ValueError("invalid or duplicate materialized shape label")
        result[label] = shape
    return result


def _two_layer_operator(label: str, shape: dict[str, Any]) -> OperatorSpec:
    message_input = int(shape["message_dim"]) + 4
    embed = int(shape["message_embed_dim"])
    return OperatorSpec(
        label=label,
        layers=(
            DenseLayerSpec(message_input, embed),
            DenseLayerSpec(embed, embed),
        ),
    )


def _calibration_rows(
    payload: dict[str, Any],
) -> tuple[dict[str, OperatorSpec], tuple[ScheduleObservation, ...]]:
    if payload.get("schema") != "autorole.message-aware-runtime-batch4-frontier.v1":
        raise ValueError("unexpected batch4 frontier schema")
    shapes = _shape_map(payload)
    frontier = payload.get("frontier")
    if not isinstance(frontier, dict) or not isinstance(frontier.get("shapes"), dict):
        raise ValueError("frontier summary is missing")
    operators = {label: _two_layer_operator(label, shape) for label, shape in shapes.items()}
    observations: list[ScheduleObservation] = []
    for label in sorted(operators):
        row = frontier["shapes"].get(label)
        if not isinstance(row, dict) or set(row.get("occupancies", {})) != {"4", "6"}:
            raise ValueError("frontier calibration occupancies changed")
        for occupancy in (4, 6):
            cell = row["occupancies"][str(occupancy)]
            reference = cell["batch2_bracket"]
            target = cell["batch4"]
            observations.append(
                ScheduleObservation(
                    operator_label=label,
                    occupancy=occupancy,
                    reference_batch=2,
                    target_batch=4,
                    reference_median_cycles=float(reference["median_cycles"]),
                    target_median_cycles=float(target["median_cycles"]),
                    reference_p95_cycles=float(reference["p95_cycles_nearest_rank"]),
                    target_p95_cycles=float(target["p95_cycles_nearest_rank"]),
                )
            )
    return operators, tuple(observations)


def _validation_operator(label: str, spec: dict[str, Any]) -> OperatorSpec:
    message_input = int(spec["message_input_dim"])
    embed = int(spec["message_embed_dim"])
    operator = spec.get("message_operator")
    layers = [DenseLayerSpec(message_input, embed)]
    if operator == "two_layer_relu_mean_max":
        layers.append(DenseLayerSpec(embed, embed))
    elif operator != "one_layer_relu_mean_sum":
        raise ValueError("unexpected held-out message operator")
    return OperatorSpec(label=label, layers=tuple(layers))


def _validation_rows(
    payload: dict[str, Any],
) -> tuple[
    dict[str, OperatorSpec],
    tuple[ScheduleObservation, ...],
    dict[tuple[str, int], int],
]:
    if payload.get("schema") != "autorole.message-aware-runtime-schedule-rule.v1":
        raise ValueError("unexpected schedule-rule schema")
    summary = payload.get("summary")
    if not isinstance(summary, dict) or not isinstance(summary.get("artifacts"), dict):
        raise ValueError("schedule-rule summary is missing")
    artifacts = summary["artifacts"]
    if len(artifacts) != 5:
        raise ValueError("held-out validation requires five artifacts")
    operators: dict[str, OperatorSpec] = {}
    observations: list[ScheduleObservation] = []
    coarse: dict[tuple[str, int], int] = {}
    for label in sorted(artifacts):
        artifact = artifacts[label]
        operators[label] = _validation_operator(label, artifact["spec"])
        if set(artifact.get("occupancies", {})) != {"4", "6"}:
            raise ValueError("held-out validation occupancies changed")
        for occupancy in (4, 6):
            cell = artifact["occupancies"][str(occupancy)]
            reference = cell["batch2_bracket"]
            target = cell["batch4"]
            observations.append(
                ScheduleObservation(
                    operator_label=label,
                    occupancy=occupancy,
                    reference_batch=2,
                    target_batch=4,
                    reference_median_cycles=float(reference["median_cycles"]),
                    target_median_cycles=float(target["median_cycles"]),
                    reference_p95_cycles=float(reference["p95_cycles_nearest_rank"]),
                    target_p95_cycles=float(target["p95_cycles_nearest_rank"]),
                )
            )
            selected = int(cell["selected_batch"])
            if selected not in {2, 4}:
                raise ValueError("held-out coarse decision is not batch2/batch4")
            coarse[(label, occupancy)] = selected
    return operators, tuple(observations), coarse


def _exclusive_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _dry_manifest() -> dict[str, Any]:
    return {
        "schema": "autorole.message-aware-runtime-operator-cost-model-diagnostic.v1",
        "ready": FRONTIER_PATH.is_file() and VALIDATION_PATH.is_file(),
        "scientific_run": False,
        "writes_output": False,
        "retrospective": True,
        "calibration_source": str(FRONTIER_PATH.relative_to(ROOT)),
        "validation_source": str(VALIDATION_PATH.relative_to(ROOT)),
        "model_features": [
            "eliminated_cmsis_dense_calls",
            "sum_eliminated_log2_dense_weight_elements",
        ],
        "held_out_refit": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Retrospective message-aware operator cost-model diagnostic"
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if not args.execute:
        print(json.dumps(_dry_manifest(), sort_keys=True))
        return 0

    launch_head, launch_status = _git_state()
    if launch_status:
        raise RuntimeError("operator cost-model diagnostic requires a clean worktree")
    frontier, frontier_bytes = _load_exact(FRONTIER_PATH, FRONTIER_SHA256)
    validation, validation_bytes = _load_exact(VALIDATION_PATH, VALIDATION_SHA256)
    calibration_operators, calibration_observations = _calibration_rows(frontier)
    validation_operators, validation_observations, coarse = _validation_rows(validation)
    diagnostic = summarize_operator_cost_model_diagnostic(
        calibration_operators,
        calibration_observations,
        validation_operators,
        validation_observations,
        coarse,
    )
    final_head, final_status = _git_state()
    if (final_head, final_status) != (launch_head, launch_status):
        raise RuntimeError("repository state changed during diagnostic")
    if _sha256_path(FRONTIER_PATH) != FRONTIER_SHA256 or _sha256_path(
        VALIDATION_PATH
    ) != VALIDATION_SHA256:
        raise RuntimeError("retained input changed during diagnostic")
    state_sha256 = _sha256_path(ROOT / "ACTIVE_RESEARCH_STATE.yaml")
    result = {
        "schema": "autorole.message-aware-runtime-operator-cost-model-diagnostic.v1",
        "audit_id": "message-aware-runtime-operator-cost-model-diagnostic-v1",
        "sources": {
            "calibration": {
                "path": str(FRONTIER_PATH.relative_to(ROOT)),
                "sha256": _sha256_bytes(frontier_bytes),
                "role": "fit_only_pre_rule_development",
            },
            "validation": {
                "path": str(VALIDATION_PATH.relative_to(ROOT)),
                "sha256": _sha256_bytes(validation_bytes),
                "role": "already_consumed_retrospective_evaluation_only",
            },
        },
        "diagnostic": diagnostic,
        "decision": diagnostic["decision"],
        "provenance": {
            "commit": launch_head,
            "worktree_clean": True,
            "active_research_state_sha256": state_sha256,
            "command": [
                str(Path(sys.argv[0]).resolve().relative_to(ROOT)),
                *sys.argv[1:],
            ],
            "python": sys.version.split()[0],
            "hardware_used": False,
            "training_used": False,
            "retrospective": True,
        },
        "interpretation_boundary": diagnostic["interpretation_boundary"],
    }
    _exclusive_json(args.output_json.resolve(), result)
    print(json.dumps({"decision": result["decision"], "output": str(args.output_json)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
