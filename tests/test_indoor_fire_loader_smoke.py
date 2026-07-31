from pathlib import Path

import pandas as pd
import pytest

from autorole.data.indoor_fire import indoor_fire_root, load_indoor_fire_dataset


def _write_grouped_fixture(root: Path) -> None:
    dataset = root / "indoor_fire"
    dataset.mkdir()
    rows = []
    for experiment in range(4):
        for step in range(2):
            for node in ("Sensor_01", "Sensor_02"):
                rows.append(
                    {
                        "Date": f"2025-01-{experiment + 1:02d} 00:00:{step * 10:02d}",
                        "Sensor_ID": node,
                        "CO_Room": 1.0 + experiment,
                        "H2_Room": 2.0 + step,
                        "VOC_Room": 3.0,
                        "experiment_number": experiment,
                        "scenario_label": "fire" if experiment % 2 else "background",
                        "fire_label": "Fire" if experiment % 2 else "NoFire",
                    }
                )
    pd.DataFrame(rows).to_csv(
        dataset / "indoor_fire_detection_multisensornodes_dataset.csv", index=False
    )


def test_indoor_fire_loader_excludes_ids_and_keeps_groups_disjoint(tmp_path):
    _write_grouped_fixture(tmp_path)

    data = load_indoor_fire_dataset(tmp_path)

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


def test_indoor_fire_real_loader_smoke_when_manually_available():
    root = indoor_fire_root()
    if not root.exists():
        pytest.skip("Indoor Fire data requires one manual Mendeley download")
    data = load_indoor_fire_dataset(root.parent)
    assert "experiment_number" not in data.channel_names
    assert data.metadata["split_strategy"] == "contiguous_grouped"
