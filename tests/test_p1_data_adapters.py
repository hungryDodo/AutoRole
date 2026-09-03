from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from autorole.data.battledim import load_battledim_auxiliary_data, load_battledim_dataset
from autorole.data.flocklab_link_quality import load_flocklab_link_profile
from autorole.data.freiburg_weather import load_freiburg_weather_dataset
from autorole.data.mhealth import load_mhealth_dataset
from autorole.data.orebro_3dsen import load_orebro_3dsen
from autorole.data.pamap2 import load_pamap2_dataset


DATA_ROOT = Path.home() / "projects/datasets"


def _require(name: str) -> None:
    if not (DATA_ROOT / name).exists():
        pytest.skip(f"local {name} source is unavailable")


def test_battledim_loader_opens_only_2018_and_binds_nominal_topology() -> None:
    _require("battledim")
    data = load_battledim_dataset(DATA_ROOT)

    assert data.sensors.x.shape == (105_120, 33, 1)
    assert data.leak_rates.shape == (105_120, 14)
    assert len(data.leak_events) == 14
    assert sum(event.onset == "abrupt" for event in data.leak_events) == 6
    assert sum(event.onset == "incipient" for event in data.leak_events) == 8
    assert data.sensors.metadata["evaluation_rows_decoded"] is False
    assert data.sensors.metadata["topology_claim"].endswith("not_measured_radio")
    assert data.sensor_hop_distances.shape == (33, 33)
    assert np.array_equal(data.sensor_hop_distances, data.sensor_hop_distances.T)
    assert [
        data.sensors.split.train.size,
        data.sensors.split.val.size,
        data.sensors.split.test.size,
    ] == [52_128, 52_992, 0]


def test_battledim_auxiliary_loader_keeps_process_context_separate() -> None:
    _require("battledim")
    pressure = load_battledim_dataset(DATA_ROOT)
    context = load_battledim_auxiliary_data(DATA_ROOT)

    assert context.demands_lph.shape == (105_120, 82)
    assert context.flows_m3h.shape == (105_120, 3)
    assert context.levels_m.shape == (105_120, 1)
    assert len(context.demand_ids) == 82
    assert len(context.flow_ids) == 3
    assert len(context.level_ids) == 1
    assert np.array_equal(
        pressure.sensors.timestamps.astype("datetime64[s]"), context.timestamps
    )
    assert all(np.all(np.isfinite(values)) for values in (
        context.demands_lph,
        context.flows_m3h,
        context.levels_m,
    ))


def test_freiburg_loader_preserves_imputed_mask_and_sealed_boundary() -> None:
    _require("freiburg_weather")
    data = load_freiburg_weather_dataset(DATA_ROOT)
    assert data.x.shape == (5808, 41, 2)
    assert 0 < data.mask.sum() < data.mask.size
    assert [data.split.train.size, data.split.val.size, data.split.test.size] == [2928, 1416, 1464]
    assert data.metadata["sealed_rows_decoded"] is False
    assert data.metadata["first_byte_skipped_sealed_timestamp"] == "2023-05-01T00:00:00Z"
    assert data.metadata["topology_claim"] == "g_sense_only_not_measured_radio_or_interaction_graph"
    assert data.coords.shape == (41, 3)


def test_orebro_loader_preserves_whole_experiments_and_keeps_test_members_closed() -> None:
    _require("orebro_3dsen")
    data = load_orebro_3dsen(DATA_ROOT)
    assert [item.condition.experiment_id for item in data.experiments] == [1, 2, 3, 5, 6, 7, 8, 9]
    assert data.unopened_experiment_ids == (4, 10)
    assert data.coordinates_m.shape == (27, 3)
    assert data.edge_index.shape == (2, 108)
    assert data.source_manifest["coordinate_claim"].startswith("derived_nominal_geometry")
    assert data.source_manifest["graph_claim"].endswith("not_measured_radio_or_interaction_graph")
    assert all(item.concentration_ppm.shape[1] == 27 for item in data.experiments)
    assert all(np.all(np.diff(item.timestamps_s) > 0) for item in data.experiments)


def test_orebro_test_partition_requires_explicit_transition() -> None:
    _require("orebro_3dsen")
    with pytest.raises(ValueError, match="allow_test"):
        load_orebro_3dsen(DATA_ROOT, partitions=("test",))


def test_pamap2_loader_opens_only_subjects_101_to_106() -> None:
    _require("pamap2")
    data = load_pamap2_dataset(DATA_ROOT, max_rows_per_subject=32, row_stride=5)
    assert data.x.shape == (192, 3, 13)
    assert data.metadata["opened_subjects"] == [101, 102, 103, 104, 105, 106]
    assert data.metadata["sealed_subjects"] == [107, 108, 109]
    assert data.metadata["sealed_subject_members_opened"] is False
    assert data.metadata["row_stride"] == 5
    assert [data.split.train.size, data.split.val.size, data.split.test.size] == [128, 32, 32]


def test_mhealth_loader_represents_structural_absence_with_masks() -> None:
    _require("mhealth")
    data = load_mhealth_dataset(DATA_ROOT, max_rows_per_subject=32, row_stride=5)
    assert data.x.shape == (192, 3, 11)
    assert data.mask[:, 0, 3:9].sum() == 0
    assert data.mask[:, 1:, 9:].sum() == 0
    assert data.metadata["opened_subjects"] == [1, 2, 3, 4, 5, 6]
    assert data.metadata["sealed_subject_members_opened"] is False
    assert data.metadata["expected_period_seconds"] == pytest.approx(0.1)


def test_flocklab_profile_is_descriptive_consumed_month_evidence() -> None:
    _require("flocklab_link_quality")
    data = load_flocklab_link_profile(DATA_ROOT, max_rows_per_member=1_000, row_stride=50)
    assert len(data.prr) > 0
    assert set(data.month.tolist()) == {"2019-07", "2019-08", "2019-09"}
    assert set(data.platform.tolist()) == {"sky", "dpp-cc430"}
    assert data.metadata["later_months_opened"] is False
    assert data.metadata["fresh_claim_allowed"] is False
    assert data.metadata["g_sense"] is None and data.metadata["g_interact"] is None
