"""Prepare and one-shot execute the frozen OPPORTUNITY information gate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from autorole.data.opportunity import load_opportunity_gate_data
from autorole.data.opportunity_validation import validate_opportunity_gate_data
from autorole.data.types import SensorGraphData
from autorole.hardware.capacity_estimates import canonical_sha256
from autorole.train.opportunity_information_contract import (
    opportunity_information_plan,
)
from autorole.train.opportunity_information_gate import (
    FAIL_ACTION,
    PASS_ACTION,
    OpportunityValidationRun,
    OpportunityInformationConfig,
    run_opportunity_information_gate,
)
from autorole.train.opportunity_information_model import (
    FEATURE_DIM,
    ML_BOTH_ARMS_CLASS_CODES,
    WeightedRidgeModel,
    reporter_pairs,
)
from autorole.train.opportunity_information_prepare import (
    CLASS_WEIGHT_SCOPE,
    OpportunityPreparedModel,
    OpportunityTrainRun,
    prepare_opportunity_information,
)
from autorole.utils.provenance import sha256_path, verify_file_evidence


TRAIN_ARTIFACT_KEYS = {
    "model_weights",
    "class_codes",
    "class_weights",
    "static_pairs",
    "normalization_mean",
    "normalization_denominator",
}


def _ranges(data: SensorGraphData, subjects: set[int]) -> list[dict[str, object]]:
    ranges = data.metadata.get("group_ranges")
    if not isinstance(ranges, list):
        raise ValueError("OPPORTUNITY group ranges are unavailable")
    selected = [row for row in ranges if int(row["subject"]) in subjects]
    if not selected or any(not isinstance(row, dict) for row in selected):
        raise ValueError("OPPORTUNITY requested subject groups are unavailable")
    return selected


def _normalized(data: SensorGraphData) -> SensorGraphData:
    normalized = data.normalized_copy()
    if normalized.normalization is None:
        raise ValueError("OPPORTUNITY train-only normalization is unavailable")
    return normalized


def _train_runs(data: SensorGraphData) -> tuple[OpportunityTrainRun, ...]:
    validate_opportunity_gate_data(data, "train_design")
    normalized = _normalized(data)
    hashes = data.metadata["source"]["data_member_sha256"]
    result = []
    for row in _ranges(data, {1, 2}):
        start, stop = int(row["start"]), int(row["stop"])
        file_name = str(row["file_name"])
        result.append(
            OpportunityTrainRun(
                subject=int(row["subject"]),
                run_name=str(row["run"]),
                values=normalized.x[start:stop],
                mask=normalized.mask[start:stop],
                labels=np.asarray(normalized.labels["ML_Both_Arms"][start:stop]),
                source_sha256=str(hashes[file_name]),
            )
        )
    return tuple(result)


def _validation_runs(data: SensorGraphData) -> tuple[OpportunityValidationRun, ...]:
    validate_opportunity_gate_data(data, "validation_execute")
    normalized = _normalized(data)
    result = []
    for row in _ranges(data, {3}):
        start, stop = int(row["start"]), int(row["stop"])
        result.append(
            OpportunityValidationRun(
                file_name=str(row["file_name"]),
                values=normalized.x[start:stop],
                mask=normalized.mask[start:stop],
                labels=np.asarray(normalized.labels["ML_Both_Arms"][start:stop]),
            )
        )
    return tuple(result)


def _json_pair_losses(prepared: OpportunityPreparedModel) -> list[dict[str, object]]:
    rows = []
    for target, pairs in sorted(prepared.oof_pair_group_losses.items()):
        for pair, groups in sorted(pairs.items()):
            rows.append(
                {
                    "target": target,
                    "pair": list(pair),
                    "group_losses": dict(sorted(groups.items())),
                }
            )
    return rows


def _train_manifest(
    plan: Mapping,
    prepared: OpportunityPreparedModel,
    data: SensorGraphData,
    artifact_evidence: Mapping[str, object],
) -> dict[str, object]:
    folds = [
        {
            "run_name": fold.run_name,
            "held_groups": list(fold.held_groups),
            "fit_groups": list(fold.fit_groups),
            "fit_model_sha256": fold.fit_model_sha256,
            "fit_row_count": fold.fit_row_count,
            "fit_class_weights": {
                str(code): value for code, value in fold.fit_class_weights.items()
            },
            "class_weight_scope": fold.class_weight_scope,
        }
        for fold in prepared.oof_folds
    ]
    normalization = data.normalization
    if normalization is None:
        raise ValueError("OPPORTUNITY normalization disappeared during prepare")
    manifest = {
        "schema": "autorole.opportunity-information-train-manifest.v1",
        "evidence_scope": "s1_s2_archive_contract_and_source_bound",
        "prepared_contract": plan["contract"],
        "prepared_contract_sha256": plan["contract"]["contract_sha256"],
        "archive": plan["archive"],
        "train_source_snapshot": plan["train_source_snapshot"],
        "numeric_runtime": plan["numeric_runtime"],
        "artifact": dict(artifact_evidence),
        "class_codes": list(prepared.class_codes),
        "class_weights": {str(key): value for key, value in prepared.class_weights.items()},
        "class_weight_scope": prepared.class_weight_scope,
        "static_pairs_by_target": {
            str(target): list(pair)
            for target, pair in prepared.static_pairs_by_target.items()
        },
        "oof_folds": folds,
        "oof_pair_group_losses": _json_pair_losses(prepared),
        "train_summary": prepared.train_summary,
        "normalization": {
            "mean": normalization.mean.tolist(),
            "denominator": normalization.std.tolist(),
            "contract": normalization.contract,
        },
        "authorized_subjects": [1, 2],
        "validation_or_test_opened": False,
        "held_out_test_consulted": False,
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    return manifest


def _atomic_json(path: Path, payload: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def prepare_opportunity_information_gate(contract: Mapping, provenance: Mapping) -> dict:
    plan = opportunity_information_plan(contract, provenance)
    if contract["train_binding"]["state"] != "pending":
        raise ValueError("OPPORTUNITY train preparation requires pending binding state")
    artifact = Path(plan["outputs"]["train_artifact"])
    manifest_path = Path(plan["outputs"]["train_manifest"])
    if artifact.exists() or manifest_path.exists():
        raise ValueError("OPPORTUNITY train preparation refuses to overwrite evidence")
    data = load_opportunity_gate_data(phase="train_design")
    prepared = prepare_opportunity_information(
        _train_runs(data), ridge=float(plan["config"]["ridge"])
    )
    normalization = data.normalization
    if normalization is None:
        raise ValueError("OPPORTUNITY normalization is unavailable")
    artifact.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_temporary = artifact.with_suffix(artifact.suffix + ".staging")
    manifest_temporary = manifest_path.with_suffix(manifest_path.suffix + ".staging")
    if artifact_temporary.exists() or manifest_temporary.exists():
        raise ValueError("OPPORTUNITY train preparation found stale staging evidence")
    arrays = {
        "model_weights": prepared.model_weights.astype(np.float64),
        "class_codes": np.asarray(prepared.class_codes, dtype=np.int64),
        "class_weights": np.asarray(
            [prepared.class_weights[code] for code in prepared.class_codes],
            dtype=np.float64,
        ),
        "static_pairs": np.asarray(
            [prepared.static_pairs_by_target[target] for target in range(5)],
            dtype=np.int8,
        ),
        "normalization_mean": normalization.mean.astype(np.float32),
        "normalization_denominator": normalization.std.astype(np.float32),
    }
    try:
        with artifact_temporary.open("wb") as destination:
            np.savez(destination, **arrays)
        artifact_evidence = {
            "path": str(artifact.resolve()),
            "size_bytes": artifact_temporary.stat().st_size,
            "sha256": sha256_path(artifact_temporary),
            "purpose": "opportunity_train_model",
        }
        manifest = _train_manifest(plan, prepared, data, artifact_evidence)
        manifest_temporary.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        repeated_plan = opportunity_information_plan(contract, provenance)
        if repeated_plan != plan:
            raise ValueError("OPPORTUNITY contract, source, or archive changed during prepare")
        artifact_temporary.replace(artifact)
        manifest_temporary.replace(manifest_path)
    except BaseException:
        artifact_temporary.unlink(missing_ok=True)
        manifest_temporary.unlink(missing_ok=True)
        raise
    return manifest


def _load_manifest(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("OPPORTUNITY train manifest must be a mapping")
    declared = payload.pop("manifest_sha256", None)
    if declared != canonical_sha256(payload):
        raise ValueError("OPPORTUNITY train manifest SHA-256 mismatch")
    payload["manifest_sha256"] = declared
    return payload


def _load_prepared(plan: Mapping) -> tuple[OpportunityPreparedModel, dict]:
    manifest_path = Path(plan["outputs"]["train_manifest"])
    binding = plan.get("train_binding")
    if not isinstance(binding, Mapping) or binding.get("state") != "frozen":
        raise ValueError("OPPORTUNITY execute requires a frozen train binding")
    if sha256_path(manifest_path) != binding.get("manifest_file_sha256"):
        raise ValueError("OPPORTUNITY train manifest differs from frozen binding")
    manifest = _load_manifest(manifest_path)
    if (
        manifest.get("prepared_contract_sha256") != binding.get("prepared_contract_sha256")
        or manifest.get("archive") != plan["archive"]
        or manifest.get("train_source_snapshot") != plan["train_source_snapshot"]
        or manifest.get("numeric_runtime") != plan["numeric_runtime"]
        or manifest.get("validation_or_test_opened") is not False
        or manifest.get("held_out_test_consulted") is not False
        or manifest.get("class_weight_scope") != CLASS_WEIGHT_SCOPE
    ):
        raise ValueError("OPPORTUNITY train manifest binding changed")
    artifact_path = verify_file_evidence(manifest.get("artifact"))
    if manifest["artifact"]["sha256"] != binding.get("artifact_sha256"):
        raise ValueError("OPPORTUNITY train artifact differs from frozen binding")
    if artifact_path.resolve() != Path(plan["outputs"]["train_artifact"]).resolve():
        raise ValueError("OPPORTUNITY train artifact path changed")
    with np.load(artifact_path, allow_pickle=False) as raw:
        if set(raw.files) != TRAIN_ARTIFACT_KEYS:
            raise ValueError("OPPORTUNITY train artifact keys changed")
        arrays = {name: raw[name].copy() for name in raw.files}
    classes = tuple(int(value) for value in arrays["class_codes"])
    weights = arrays["model_weights"]
    class_weight_values = arrays["class_weights"]
    static_rows = arrays["static_pairs"]
    if (
        classes != ML_BOTH_ARMS_CLASS_CODES
        or weights.shape != (FEATURE_DIM + 1, len(classes))
        or class_weight_values.shape != (len(classes),)
        or static_rows.shape != (5, 2)
        or not np.all(np.isfinite(weights))
        or not np.all(np.isfinite(class_weight_values))
        or np.any(class_weight_values <= 0)
    ):
        raise ValueError("OPPORTUNITY train artifact arrays changed")
    static = {target: tuple(int(value) for value in static_rows[target]) for target in range(5)}
    if any(static[target] not in reporter_pairs(target) for target in range(5)):
        raise ValueError("OPPORTUNITY train artifact static pairs changed")
    class_weights = dict(zip(classes, class_weight_values.tolist(), strict=True))
    if manifest.get("class_codes") != list(classes) or manifest.get("class_weights") != {
        str(key): value for key, value in class_weights.items()
    } or manifest.get("static_pairs_by_target") != {
        str(target): list(pair) for target, pair in static.items()
    }:
        raise ValueError("OPPORTUNITY train artifact disagrees with manifest")
    prepared = OpportunityPreparedModel(
        final_model=WeightedRidgeModel(weights, FEATURE_DIM, classes),
        class_codes=classes,
        class_weights=class_weights,
        class_weight_scope=CLASS_WEIGHT_SCOPE,
        static_pairs_by_target=static,
        oof_pair_group_losses={},
        oof_folds=(),
        train_summary=dict(manifest["train_summary"]),
    )
    return prepared, {**manifest, "arrays": arrays}


def execute_opportunity_information_gate(contract: Mapping, provenance: Mapping) -> dict:
    plan = opportunity_information_plan(contract, provenance)
    result_path = Path(plan["outputs"]["result"])
    if result_path.exists():
        raise ValueError("OPPORTUNITY information gate refuses to overwrite its result")
    prepared, manifest = _load_prepared(plan)
    data = load_opportunity_gate_data(phase="validation_execute")
    normalization = data.normalization
    arrays = manifest.pop("arrays")
    if normalization is None or not np.array_equal(
        normalization.mean, arrays["normalization_mean"]
    ) or not np.array_equal(
        normalization.std, arrays["normalization_denominator"]
    ) or normalization.contract != manifest["normalization"]["contract"]:
        raise ValueError("OPPORTUNITY validation normalization changed from prepare")
    unbound = run_opportunity_information_gate(
        _validation_runs(data),
        prepared.final_model,
        prepared.static_pairs_by_target,
        prepared.class_weights,
        OpportunityInformationConfig(**plan["config"]),
    )
    if unbound.get("schema") != "autorole.opportunity-information-result.unbound.v1":
        raise ValueError("OPPORTUNITY core returned an unsupported evidence scope")
    if opportunity_information_plan(contract, provenance) != plan:
        raise ValueError("OPPORTUNITY contract, source, or archive changed during execute")
    outcome = dict(unbound)
    outcome.pop("unbound_outcome", None)
    result = {
        **plan,
        **outcome,
        "schema": "autorole.opportunity-information-result.v1",
        "evidence_scope": "contract_archive_train_artifact_and_s3_bound",
        "train_binding": {
            "artifact": manifest["artifact"],
            "manifest_sha256": manifest["manifest_sha256"],
            "trace_sha256": manifest["train_summary"]["trace_sha256"],
        },
        "validation_binding": {
            "subjects": [3],
            "run_count": 6,
            "group_count": 30,
            "held_out_test_consulted": False,
            "member_sha256": {
                name: digest
                for name, digest in data.metadata["source"]["data_member_sha256"].items()
                if name.startswith("S3-")
            },
        },
        "decision": PASS_ACTION if outcome["passed"] else FAIL_ACTION,
    }
    result["result_sha256"] = canonical_sha256(result)
    _atomic_json(result_path, result)
    return result


__all__ = [
    "execute_opportunity_information_gate",
    "prepare_opportunity_information_gate",
]
