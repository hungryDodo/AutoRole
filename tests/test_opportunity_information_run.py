from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from autorole.hardware.capacity_estimates import canonical_sha256
from autorole.train.opportunity_information_model import (
    FEATURE_DIM,
    ML_BOTH_ARMS_CLASS_CODES,
    reporter_pairs,
)
from autorole.train.opportunity_information_prepare import CLASS_WEIGHT_SCOPE
from autorole.train.opportunity_information_run import _load_prepared
from autorole.utils.provenance import file_evidence, sha256_path


def _bound_fixture(tmp_path: Path) -> tuple[dict, Path, Path]:
    artifact = tmp_path / "train.npz"
    manifest_path = tmp_path / "train.json"
    classes = np.asarray(ML_BOTH_ARMS_CLASS_CODES, dtype=np.int64)
    class_weights = np.ones(len(classes), dtype=np.float64)
    static = np.asarray([reporter_pairs(target)[0] for target in range(5)], dtype=np.int8)
    with artifact.open("wb") as destination:
        np.savez(
            destination,
            model_weights=np.zeros((FEATURE_DIM + 1, len(classes)), dtype=np.float64),
            class_codes=classes,
            class_weights=class_weights,
            static_pairs=static,
            normalization_mean=np.zeros(13, dtype=np.float32),
            normalization_denominator=np.ones(13, dtype=np.float32),
        )
    contract = {"contract_sha256": "a" * 64}
    archive = {"sha256": "b" * 64, "size_bytes": 1, "path": "archive.zip"}
    source = {"sha256": "c" * 64, "file_count": 1, "files": []}
    runtime = {"numpy_version": np.__version__}
    manifest = {
        "schema": "autorole.opportunity-information-train-manifest.v1",
        "evidence_scope": "s1_s2_archive_contract_and_source_bound",
        "prepared_contract": contract,
        "prepared_contract_sha256": contract["contract_sha256"],
        "archive": archive,
        "train_source_snapshot": source,
        "numeric_runtime": runtime,
        "artifact": file_evidence(artifact, purpose="opportunity_train_model"),
        "class_codes": classes.tolist(),
        "class_weights": {str(code): 1.0 for code in classes.tolist()},
        "class_weight_scope": CLASS_WEIGHT_SCOPE,
        "static_pairs_by_target": {
            str(target): static[target].tolist() for target in range(5)
        },
        "oof_folds": [],
        "oof_pair_group_losses": [],
        "train_summary": {"trace_sha256": "d" * 64},
        "normalization": {
            "mean": [0.0] * 13,
            "denominator": [1.0] * 13,
            "contract": {},
        },
        "authorized_subjects": [1, 2],
        "validation_or_test_opened": False,
        "held_out_test_consulted": False,
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8")
    plan = {
        "outputs": {
            "train_artifact": str(artifact),
            "train_manifest": str(manifest_path),
        },
        "archive": archive,
        "train_source_snapshot": source,
        "numeric_runtime": runtime,
        "train_binding": {
            "state": "frozen",
            "prepared_contract_sha256": contract["contract_sha256"],
            "artifact_sha256": sha256_path(artifact),
            "manifest_file_sha256": sha256_path(manifest_path),
        },
    }
    return plan, artifact, manifest_path


def test_load_prepared_requires_external_artifact_and_manifest_binding(tmp_path: Path) -> None:
    plan, artifact, manifest = _bound_fixture(tmp_path)
    prepared, loaded = _load_prepared(plan)
    assert prepared.model_weights.shape == (FEATURE_DIM + 1, 18)
    assert loaded["held_out_test_consulted"] is False

    raw = dict(np.load(artifact, allow_pickle=False))
    raw["model_weights"] = raw["model_weights"].copy()
    raw["model_weights"][0, 0] = 1.0
    with artifact.open("wb") as destination:
        np.savez(destination, **raw)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["artifact"]["sha256"] = sha256_path(artifact)
    payload["artifact"]["size_bytes"] = artifact.stat().st_size
    payload.pop("manifest_sha256")
    payload["manifest_sha256"] = canonical_sha256(payload)
    manifest.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="manifest differs from frozen binding"):
        _load_prepared(plan)


def test_load_prepared_rejects_pending_binding_before_artifact_read(tmp_path: Path) -> None:
    plan, artifact, _ = _bound_fixture(tmp_path)
    plan["train_binding"] = {
        "state": "pending",
        "prepared_contract_sha256": None,
        "artifact_sha256": None,
        "manifest_file_sha256": None,
    }
    artifact.unlink()
    with pytest.raises(ValueError, match="requires a frozen train binding"):
        _load_prepared(plan)
