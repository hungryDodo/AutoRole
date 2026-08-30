from pathlib import Path

import pandas as pd
import pytest

from autorole.data.indoor_fire import indoor_fire_root, load_indoor_fire_dataset
from autorole.data.industrial_fire import load_industrial_fire_dataset


def _write_grouped_fixture(
    root: Path, directory: str = "indoor_fire", *, industrial_schema: bool = False
) -> Path:
    dataset = root / directory / "download-all" / "files"
    dataset.mkdir(parents=True)
    rows = []
    for experiment in range(4):
        for step in range(2):
            for node in ("Sensor_01", "Sensor_02"):
                row = {
                        "Date": f"2025-01-{experiment + 1:02d} 00:00:{step * 10:02d}",
                        "Sensor_ID": node,
                        "CO_Room": 1.0 + experiment,
                        "H2_Room": 2.0 + step,
                        "VOC_Room": 3.0,
                        "experiment_number": experiment,
                        "scenario_label": "fire" if experiment % 2 else "background",
                        "progress_label": (
                            "Ventilating"
                            if not industrial_schema and experiment == 3 and step == 1
                            else "Unknown"
                        ),
                    }
                if industrial_schema:
                    row.update(
                        {
                            "fire": 1 if experiment % 2 else 0,
                            "nuisance": 1 if experiment == 2 else 0,
                            "anomaly_label": 1 if experiment > 0 else 0,
                        }
                    )
                else:
                    row["fire_label"] = "Fire" if experiment % 2 else "NoFire"
                rows.append(row)
    pd.DataFrame(rows).to_csv(
        dataset / "indoor_fire_detection_multisensornodes_dataset.csv", index=False
    )
    return dataset / "indoor_fire_detection_multisensornodes_dataset.csv"


def test_indoor_fire_loader_excludes_ids_and_keeps_groups_disjoint(tmp_path):
    source = _write_grouped_fixture(tmp_path)

    data = load_indoor_fire_dataset(
        tmp_path,
        exclude_progress=["Ventilating"],
        preprocessing_profile="test_remove_ventilation",
    )

    assert data.channel_names == ["CO_Room", "H2_Room", "VOC_Room"]
    assert "experiment_number" not in data.channel_names
    assert data.coords is None
    assert data.edge_index.shape == (2, 0)
    groups = data.metadata["split_groups"]
    assert set(groups["train"]).isdisjoint(groups["val"])
    assert set(groups["train"]).isdisjoint(groups["test"])
    assert set(groups["val"]).isdisjoint(groups["test"])
    assert data.labels["event"].min() == 0
    assert data.labels["event"].max() == 1
    assert data.metadata["excluded_progress_rows"] == 2
    assert data.metadata["preprocessing_profile"] == "test_remove_ventilation"
    assert data.metadata["time_gap_count"] == 3
    assert data.metadata["sequence_group_boundary_count"] == 3
    assert data.metadata["sequence_reset_indices"] == [0, 2, 4, 6]
    assert len(data.metadata["groups_by_time"]) == data.x.shape[0]
    assert data.metadata["groups_by_time"][0] == data.metadata["groups_by_time"][1]
    assert data.metadata["groups_by_time"][1] != data.metadata["groups_by_time"][2]
    assert data.metadata["source_size_bytes"] == source.stat().st_size
    assert len(data.metadata["source_sha256"]) == 64
    assert data.metadata["source_doi"] == "10.17632/npk2zcm85h.2"


def test_industrial_fire_has_distinct_dataset_identity(tmp_path):
    _write_grouped_fixture(
        tmp_path, "indoor_fire_industrial", industrial_schema=True
    )

    data = load_industrial_fire_dataset(tmp_path)

    assert data.metadata["dataset"] == "industrial_fire"
    assert data.metadata["label_column"] == "fire"
    assert data.labels["event"][:, 0].tolist() == [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    assert data.metadata["source_license"] == "CC BY 4.0"
    assert data.metadata["coordinate_provenance"] == "absent"
    assert set(data.labels) >= {
        "event",
        "publisher_anomaly",
        "publisher_nuisance",
        "semantic_fire",
        "semantic_nuisance",
    }


def test_fire_loader_enforces_requested_portable_channels(tmp_path):
    _write_grouped_fixture(tmp_path)

    data = load_indoor_fire_dataset(tmp_path, channels=["H2_Room", "CO_Room"])

    assert data.channel_names == ["H2_Room", "CO_Room"]
    with pytest.raises(ValueError, match="absent"):
        load_indoor_fire_dataset(tmp_path, channels=["PM05_Room"])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_indoor_fire_dataset(tmp_path, expected_sha256="0" * 64)


def test_fire_loader_records_train_only_q7_normalization(tmp_path):
    _write_grouped_fixture(tmp_path)

    data = load_indoor_fire_dataset(
        tmp_path,
        normalization_method="q7_robust_symmetric",
        normalization_percentile=99.0,
        normalization_q7_target=0.9,
    )

    contract = data.normalization.contract
    assert contract["method"] == "q7_robust_symmetric"
    assert contract["fit_split"] == "train_only"
    assert contract["absolute_percentile"] == 99.0
    assert contract["q7_target"] == 0.9
    assert contract["representable_range"] == [-1.0, 127.0 / 128.0]
    assert len(contract["train_split_sha256"]) == 64
    assert len(contract["transform_sha256"]) == 64


def test_indoor_fire_real_loader_smoke_when_manually_available():
    root = indoor_fire_root()
    if not root.exists():
        pytest.skip("Indoor Fire data requires one manual Mendeley download")
    data = load_indoor_fire_dataset(root.parent)
    assert "experiment_number" not in data.channel_names
    assert data.metadata["split_strategy"] == "binary_stratified_complete_groups"
    assert all(
        data.metadata["split_label_counts"][name]["positive"] > 0
        for name in ("train", "val", "test")
    )
