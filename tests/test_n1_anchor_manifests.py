"""RED/GREEN coverage for the N1 data-manifest boundary."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from autorole.data.n1_anchor_manifests import (
    ANCHOR_INPUT_DIMS,
    SplitSpan,
    build_fold_local_q7_normalization_manifest,
    build_source_manifest,
    build_split_manifest,
    build_static_graph_manifest,
    canonical_sha256,
    sha256_file,
    validate_anchor_manifest_bundle,
    validate_fold_local_q7_normalization_manifest,
    validate_source_manifest,
)


def _sha(text: str) -> str:
    return sha256(text.encode()).hexdigest()


def _spans() -> tuple[SplitSpan, ...]:
    return (
        SplitSpan("train-a", "train", 0, 4, "reset-a"),
        SplitSpan("val-a", "val", 4, 6, "reset-b"),
        SplitSpan("test-a", "test", 6, 8, "reset-c"),
    )


def _source(dataset_id: str) -> dict[str, object]:
    return build_source_manifest(dataset_id)


def test_file_hash_is_exact_and_refuses_nonfiles(tmp_path: Path) -> None:
    source = tmp_path / "raw.bin"
    source.write_bytes(b"N1-raw")
    assert sha256_file(source) == _sha("N1-raw")
    with pytest.raises(ValueError, match="regular file"):
        sha256_file(tmp_path / "missing.bin")


def test_source_split_and_graph_bundle_is_hash_bound() -> None:
    source = _source("uci_hydraulic_ps1")
    split = build_split_manifest("uci_hydraulic_ps1", _spans())
    graph = build_static_graph_manifest(
        "uci_hydraulic_ps1", node_ids=("PS1", "PS2", "PS3", "PS4", "PS5", "PS6"),
    )
    values = np.arange(8 * 2 * 1, dtype=np.float32).reshape(8, 2, 1)
    mask = np.ones_like(values, dtype=np.uint8)
    normalization = build_fold_local_q7_normalization_manifest(
        "uci_hydraulic_ps1", values, mask, split, fold_id="outer-0"
    )
    bundle = {
        "source_manifest": source,
        "split_manifest": split,
        "graph_manifest": graph,
        "normalization_manifest": normalization,
    }
    checked = validate_anchor_manifest_bundle(bundle)
    assert checked["bundle_sha256"] == canonical_sha256({key: bundle[key] for key in bundle})
    assert checked["graph_manifest"]["graph_semantics"].endswith("not_physical")


@pytest.mark.parametrize("field", ("raw_files", "prepared_files", "raw_root_name"))
def test_source_manifest_rejects_tampered_or_resigned_roster(field: str) -> None:
    source = _source("uci_hydraulic_ps1")
    if field.endswith("files"):
        source[field][0]["sha256"] = _sha("substitute")
    else:
        source[field] = "substitute-root"
    source["manifest_sha256"] = canonical_sha256({key: value for key, value in source.items() if key != "manifest_sha256"})
    with pytest.raises(ValueError, match="source"):
        validate_source_manifest(source)


def test_split_rejects_group_reset_and_window_crossing_contamination() -> None:
    with pytest.raises(ValueError, match="group"):
        build_split_manifest("uci_hydraulic_ps1", (
            SplitSpan("same", "train", 0, 3, "reset-a"),
            SplitSpan("same", "val", 3, 5, "reset-b"),
        ))
    with pytest.raises(ValueError, match="reset"):
        build_split_manifest("uci_hydraulic_ps1", (
            SplitSpan("train", "train", 0, 3, "same-reset"),
            SplitSpan("val", "val", 3, 5, "same-reset"),
        ))
    with pytest.raises(ValueError, match="overlap"):
        build_split_manifest("uci_hydraulic_ps1", (
            SplitSpan("train", "train", 0, 4, "reset-a"),
            SplitSpan("val", "val", 3, 5, "reset-b"),
        ))


@pytest.mark.parametrize("dataset_id,gap", (
    ("indoor_fire", "groups_by_time"),
    ("intel_lab", "group_reset"),
))
def test_missing_provenance_is_explicit_not_invented(dataset_id: str, gap: str) -> None:
    manifest = build_split_manifest(dataset_id, (), missing_evidence=(gap,))
    assert manifest["status"] == "NOT_READY"
    assert manifest["missing_evidence"] == [gap]
    with pytest.raises(ValueError, match="NOT_READY"):
        build_fold_local_q7_normalization_manifest(
            dataset_id,
            np.zeros((2, 1, ANCHOR_INPUT_DIMS[dataset_id]), dtype=np.float32),
            np.ones((2, 1, ANCHOR_INPUT_DIMS[dataset_id]), dtype=np.uint8),
            manifest,
            fold_id="outer-0",
        )


def test_q7_statistics_are_train_only_and_dimensional() -> None:
    split = build_split_manifest("indoor_fire", _spans())
    values = np.zeros((8, 1, 5), dtype=np.float32)
    values[:4] = 2.0
    values[4:] = 9_999.0
    mask = np.ones_like(values, dtype=np.uint8)
    baseline = build_fold_local_q7_normalization_manifest("indoor_fire", values, mask, split, fold_id="outer-0")
    changed = values.copy()
    changed[4:] = -9_999.0
    held_changed = build_fold_local_q7_normalization_manifest("indoor_fire", changed, mask, split, fold_id="outer-0")
    assert baseline == held_changed
    assert baseline["input_dim"] == 5
    assert baseline["fit_split"] == "train"
    assert baseline["q7_target_abs"] == 0.95
    validate_fold_local_q7_normalization_manifest(baseline, split_manifest=split)


def test_normalization_rejects_resigned_val_contamination_and_wrong_dimension() -> None:
    split = build_split_manifest("intel_lab", _spans())
    values = np.arange(8 * 1 * 4, dtype=np.float32).reshape(8, 1, 4)
    mask = np.ones_like(values, dtype=np.uint8)
    manifest = build_fold_local_q7_normalization_manifest("intel_lab", values, mask, split, fold_id="outer-1")
    tampered = deepcopy(manifest)
    tampered["fit_split"] = "val"
    tampered["manifest_sha256"] = canonical_sha256({key: value for key, value in tampered.items() if key != "manifest_sha256"})
    with pytest.raises(ValueError, match="train"):
        validate_fold_local_q7_normalization_manifest(tampered, split_manifest=split)
    with pytest.raises(ValueError, match="input dimension"):
        build_fold_local_q7_normalization_manifest("intel_lab", values[..., :3], mask[..., :3], split, fold_id="outer-1")


def test_bundle_rejects_cross_anchor_source_and_graph_substitution() -> None:
    split = build_split_manifest("uci_hydraulic_ps1", _spans())
    values = np.zeros((8, 1, 1), dtype=np.float32)
    normalization = build_fold_local_q7_normalization_manifest(
        "uci_hydraulic_ps1", values, np.ones_like(values, dtype=np.uint8), split, fold_id="outer-0"
    )
    with pytest.raises(ValueError, match="dataset identity"):
        validate_anchor_manifest_bundle({
            "source_manifest": _source("indoor_fire"), "split_manifest": split,
            "graph_manifest": build_static_graph_manifest(
                "uci_hydraulic_ps1", node_ids=("PS1", "PS2", "PS3", "PS4", "PS5", "PS6")
            ),
            "normalization_manifest": normalization,
        })


def test_split_rejects_bool_and_duplicate_missing_evidence_attacks() -> None:
    with pytest.raises(ValueError, match="start"):
        build_split_manifest("uci_hydraulic_ps1", (
            SplitSpan("train", "train", True, 2, "reset-a"),
        ))
    with pytest.raises(ValueError, match="unique"):
        build_split_manifest("indoor_fire", (), missing_evidence=("groups_by_time", "groups_by_time"))


def test_graphs_are_static_and_have_only_the_authorized_semantics() -> None:
    uci = build_static_graph_manifest("uci_hydraulic_ps1", node_ids=("PS1", "PS2", "PS3", "PS4", "PS5", "PS6"))
    assert uci["edges"] == [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]]
    indoor = build_static_graph_manifest("indoor_fire", node_ids=("n0", "n1", "n2", "n3", "n4"), seed=20260812)
    assert indoor["graph_semantics"] == "seeded_static_virtual_policy_graph_not_physical"
    intel = build_static_graph_manifest("intel_lab", node_ids=tuple(str(value) for value in range(1, 55)))
    assert intel["graph_semantics"] == "static_coordinate_derived_policy_graph_not_physical"
    assert len(intel["edges"]) == 216
    assert [5, 2] in intel["edges"] and [32, 2] not in intel["edges"]  # equal-distance cutoff: lower source index wins
    graph_attack = deepcopy(intel)
    graph_attack["graph_semantics"] = "physical_radio_graph"
    graph_attack["manifest_sha256"] = canonical_sha256({key: value for key, value in graph_attack.items() if key != "manifest_sha256"})
    with pytest.raises(ValueError, match="Intel coordinate-derived"):
        from autorole.data.n1_anchor_manifests import validate_static_graph_manifest
        validate_static_graph_manifest(graph_attack)
    with pytest.raises(ValueError, match="seed"):
        build_static_graph_manifest("indoor_fire", node_ids=("n0", "n1", "n2", "n3", "n4"), seed=7)


@pytest.mark.parametrize(
    ("field", "replacement"),
    (
        ("edges", [[0, 2], [1, 2]]),
        ("coordinate_sha256", _sha("attacker-coordinate-bytes")),
        ("node_ids", ["2", "1", *[str(value) for value in range(3, 55)]]),
        ("graph_parameters", {"mode": "coord_knn", "k": 1, "directed": True, "self_loops": False, "radius": None, "distance": "squared_euclidean", "neighbor_order": "distance_then_source_index", "edge_order": "source_then_destination"}),
        ("graph_parameters", {"mode": "coord_knn", "k": 4, "directed": False, "self_loops": False, "radius": None, "distance": "squared_euclidean", "neighbor_order": "distance_then_source_index", "edge_order": "source_then_destination"}),
        ("graph_parameters", {"mode": "coord_knn", "k": 4, "directed": True, "self_loops": False, "radius": None, "distance": "squared_euclidean", "neighbor_order": "source_index_then_distance", "edge_order": "source_then_destination"}),
        ("graph_parameters", {"mode": "coord_knn", "k": 4, "directed": True, "self_loops": False, "radius": None, "distance": "squared_euclidean", "neighbor_order": "distance_then_source_index", "edge_order": "destination_then_source"}),
    ),
)
def test_intel_graph_rejects_resigned_edge_coordinate_parameter_order_and_tie_attacks(
    field: str, replacement: object,
) -> None:
    from autorole.data.n1_anchor_manifests import validate_static_graph_manifest

    graph = build_static_graph_manifest("intel_lab", node_ids=tuple(str(value) for value in range(1, 55)))
    attacked = deepcopy(graph)
    attacked[field] = replacement
    attacked["manifest_sha256"] = canonical_sha256({key: value for key, value in attacked.items() if key != "manifest_sha256"})
    with pytest.raises(ValueError, match="Intel"):
        validate_static_graph_manifest(attacked)


def test_intel_graph_rejects_resigned_edge_list_order_attack() -> None:
    from autorole.data.n1_anchor_manifests import validate_static_graph_manifest

    graph = build_static_graph_manifest("intel_lab", node_ids=tuple(str(value) for value in range(1, 55)))
    attacked = deepcopy(graph)
    attacked["edges"] = list(reversed(attacked["edges"]))
    attacked["manifest_sha256"] = canonical_sha256({key: value for key, value in attacked.items() if key != "manifest_sha256"})
    with pytest.raises(ValueError, match="canonical"):
        validate_static_graph_manifest(attacked)
