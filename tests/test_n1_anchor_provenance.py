"""N1 provenance readiness must be reconstructed from immutable local inputs."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.n1_anchor_provenance import (
    PROJECT_DATA_ROOT,
    build_n1_anchor_provenance_report,
    build_uci_hydraulic_anchor_bundle,
    canonical_sha256,
    validate_n1_anchor_provenance_report,
    validate_uci_hydraulic_anchor_bundle,
)
from autorole.data.n1_anchor_manifests import SplitSpan, build_split_manifest
from autorole.data.paths import resolve_data_root


ROOT = Path(__file__).resolve().parents[1]


def _resign(record: dict[str, object]) -> dict[str, object]:
    changed = deepcopy(record)
    changed["report_sha256"] = canonical_sha256(
        {key: value for key, value in changed.items() if key != "report_sha256"}
    )
    return changed


def test_real_read_only_audit_closes_only_uci_and_keeps_missing_gaps() -> None:
    report = build_n1_anchor_provenance_report()
    assert report["mode"] == "read_only_no_training_no_writes"
    anchors = {row["dataset_id"]: row for row in report["anchors"]}
    assert anchors["uci_hydraulic_ps1"]["status"] == "READY"
    assert anchors["uci_hydraulic_ps1"]["missing_evidence"] == []
    assert anchors["uci_hydraulic_ps1"]["evidence"]["cycle_count"] == 2205
    diagnostics = anchors["uci_hydraulic_ps1"]["evidence"]["saturation_diagnostics"]
    assert diagnostics["fit_scope"] == "train_only"
    assert set(diagnostics["splits"]) == {"train", "val"}
    assert anchors["indoor_fire"]["status"] == "NOT_READY"
    assert anchors["indoor_fire"]["missing_evidence"] == [
        "groups_by_time_not_bound_to_prepared_tensor",
        "full_window_to_source_binding_missing",
    ]
    assert anchors["intel_lab"]["status"] == "NOT_READY"
    assert anchors["intel_lab"]["missing_evidence"] == [
        "chronological_block_policy_not_frozen",
        "reset_boundaries_not_bound_to_prepared_tensor",
    ]
    assert validate_n1_anchor_provenance_report(report) == report


def test_report_rejects_resigned_readiness_and_missing_evidence_attacks() -> None:
    report = build_n1_anchor_provenance_report()
    changed = deepcopy(report)
    changed["anchors"][1]["status"] = "READY"
    changed["anchors"][1]["missing_evidence"] = []
    with pytest.raises(ValueError, match="does not match local reconstruction"):
        validate_n1_anchor_provenance_report(_resign(changed))

    changed = deepcopy(report)
    changed["anchors"][0]["evidence"]["cycle_count"] = 2204
    with pytest.raises(ValueError, match="does not match local reconstruction"):
        validate_n1_anchor_provenance_report(_resign(changed))


def test_uci_bundle_rejects_resigned_source_split_graph_and_normalization_attacks() -> None:
    bundle = build_uci_hydraulic_anchor_bundle()
    for key, mutate in (
        ("source_manifest", lambda value: value["raw_files"].__setitem__(0, {"relative_path": "x", "sha256": "0" * 64})),
        ("split_manifest", lambda value: value["spans"].__setitem__(0, {**value["spans"][0], "stop": 59})),
        ("graph_manifest", lambda value: value["edges"].__setitem__(0, [0, 2])),
        ("normalization_manifest", lambda value: value["center"].__setitem__(0, 0.0)),
    ):
        changed = deepcopy(bundle)
        mutate(changed[key])
        changed[key]["manifest_sha256"] = canonical_sha256(
            {name: item for name, item in changed[key].items() if name != "manifest_sha256"}
        )
        with pytest.raises(ValueError):
            validate_uci_hydraulic_anchor_bundle(changed)


def test_uci_bundle_rejects_split_leakage_and_saturation_diagnostic_attacks() -> None:
    bundle = build_uci_hydraulic_anchor_bundle()
    changed = deepcopy(bundle)
    changed["normalization_evidence"]["saturation_diagnostics"]["splits"]["train"]["saturated_count"] += 1
    changed["normalization_evidence"]["evidence_sha256"] = canonical_sha256(
        {key: value for key, value in changed["normalization_evidence"].items() if key != "evidence_sha256"}
    )
    with pytest.raises(ValueError):
        validate_uci_hydraulic_anchor_bundle(changed)


def test_saturation_diagnostics_never_index_test_values() -> None:
    from autorole.data.n1_anchor_provenance import _saturation_diagnostics

    split = build_split_manifest("uci_hydraulic_ps1", [
        SplitSpan("train", "train", 0, 2, "r0"),
        SplitSpan("val", "val", 2, 3, "r1"),
        SplitSpan("test", "test", 3, 4, "r2"),
    ])

    class NoTestValues:
        def __init__(self, values: object) -> None:
            self.values = values

        def __getitem__(self, index: object) -> object:
            indices = getattr(index, "tolist", lambda: [])()
            if 3 in indices:
                raise AssertionError("test tensor values must not be accessed")
            return self.values[index]

    values = NoTestValues(np.arange(4, dtype=np.float32).reshape(4, 1, 1))
    mask = NoTestValues(np.ones((4, 1, 1), dtype=np.float32))
    diagnostics = _saturation_diagnostics(
        values, mask, split, {"center": [0.0], "denominator": [1.0]},
    )
    assert set(diagnostics["splits"]) == {"train", "val"}


def test_bundle_rejects_resigned_test_diagnostic_injection() -> None:
    bundle = build_uci_hydraulic_anchor_bundle()
    changed = deepcopy(bundle)
    changed["normalization_evidence"]["saturation_diagnostics"]["splits"]["test"] = {
        "observed_count": 1, "saturated_count": 0, "saturation_fraction": 0.0,
    }
    changed["normalization_evidence"]["evidence_sha256"] = canonical_sha256(
        {key: value for key, value in changed["normalization_evidence"].items() if key != "evidence_sha256"}
    )
    changed["bundle_sha256"] = canonical_sha256(
        {key: value for key, value in changed.items() if key != "bundle_sha256"}
    )
    with pytest.raises(ValueError, match="normalization evidence"):
        validate_uci_hydraulic_anchor_bundle(changed)

    changed = deepcopy(bundle)
    changed["split_manifest"]["spans"][0] = {
        **changed["split_manifest"]["spans"][0], "split": "val"
    }
    changed["split_manifest"]["manifest_sha256"] = canonical_sha256(
        {key: value for key, value in changed["split_manifest"].items() if key != "manifest_sha256"}
    )
    with pytest.raises(ValueError):
        validate_uci_hydraulic_anchor_bundle(changed)


def test_cli_is_create_free_and_reports_the_same_contract() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/audit_n1_anchor_provenance.py"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    assert '"schema": "autorole.n1.anchor-provenance-readiness.v1"' in completed.stdout


def test_canonical_roots_are_part_of_the_read_only_boundary(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="canonical project"):
        build_n1_anchor_provenance_report(data_root=tmp_path)
    with pytest.raises(ValueError, match="configured read-only"):
        build_n1_anchor_provenance_report(external_raw_root=tmp_path)
    assert PROJECT_DATA_ROOT.exists()
    assert resolve_data_root().exists()
