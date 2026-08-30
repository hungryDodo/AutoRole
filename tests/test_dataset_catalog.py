from pathlib import Path

import pytest

from autorole.data.dataset_catalog import (
    DATASET_IDS,
    DatasetUnavailableError,
    dataset_spec,
    probe_dataset,
    probe_registered_datasets,
    require_dataset,
)


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


def test_catalog_covers_review_route_with_task_and_modality_metadata() -> None:
    assert DATASET_IDS == (
        "opportunity",
        "intel_lab",
        "pamap2",
        "mhealth",
        "dsads",
        "daphnet_fog",
        "wesad",
        "metropt3",
        "freiburg_weather",
        "lora_gps_gateway",
        "aerpaw_lorawan",
        "uci_hydraulic",
    )
    for dataset_id in DATASET_IDS:
        spec = dataset_spec(dataset_id)
        assert spec.modalities
        assert spec.pretraining_tasks == (
            "masked_reconstruction",
            "next_window_forecast",
            "cross_sensor_prediction",
            "contrastive_alignment",
        )
        assert spec.supervised_tasks
        assert spec.root_dirs
        assert spec.requirements

    assert dataset_spec("intel").dataset_id == "intel_lab"
    assert dataset_spec("metropt-3").dataset_id == "metropt3"
    assert dataset_spec("uci_opportunity").dataset_id == "opportunity"


def test_probe_accepts_supported_archive_and_extracted_layouts(tmp_path: Path) -> None:
    _touch(
        tmp_path
        / "opportunity"
        / "_downloads"
        / "opportunity_activity_recognition.zip"
    )
    for relative in ("data.txt", "mote_locs.txt", "connectivity.txt"):
        _touch(tmp_path / "intel_lab_data" / relative)
    for subject in range(101, 110):
        _touch(
            tmp_path
            / "pamap2"
            / "PAMAP2_Dataset"
            / "Protocol"
            / f"subject{subject}.dat"
        )
    _touch(tmp_path / "mhealth" / "_downloads" / "mhealth+dataset.zip")
    _touch(
        tmp_path
        / "dsads"
        / "_downloads"
        / "daily+and+sports+activities.zip"
    )
    _touch(
        tmp_path
        / "daphnet_fog"
        / "_downloads"
        / "daphnet+freezing+of+gait.zip"
    )
    _touch(tmp_path / "wesad" / "_downloads" / "WESAD.zip")
    _touch(tmp_path / "metropt3" / "_downloads" / "metropt_3_dataset.zip")
    _touch(
        tmp_path
        / "freiburg_weather"
        / "_downloads"
        / "Freiburg_AWS_20220901_20230831_gap_filled_data_ta_rh_Plein_et_al.csv"
    )
    _touch(
        tmp_path
        / "freiburg_weather"
        / "_downloads"
        / "Freiburg-Street-Level-Weather-Station-Network-MetaData-V1-0.csv"
    )
    _touch(
        tmp_path
        / "uci_hydraulic"
        / "_downloads"
        / "condition_monitoring_hydraulic.zip"
    )
    _touch(tmp_path / "lora_gps_gateway" / "_downloads" / "dataset.csv")
    aerpaw = tmp_path / "aerpaw_lorawan" / "_downloads"
    _touch(aerpaw / "LoRaWAN_Gateway_Performance_and_Vehicle_Tracking_Data.7z")
    for relative in (
        "LoRa_meta.sigmf-meta", "LoRa_data.sigmf-data",
        "failed_tx_packages.csv", "Gateway-dataRate-pk-Table.csv",
    ):
        _touch(aerpaw / "extracted" / relative)

    reports = probe_registered_datasets(tmp_path)
    assert tuple(reports) == DATASET_IDS
    assert all(report.available for report in reports.values())
    assert reports["pamap2"].matched["raw_recordings"].count == 9
    assert dataset_spec("mhealth").node_semantics.startswith("three_native_body_worn")
    assert dataset_spec("daphnet").dataset_id == "daphnet_fog"
    assert dataset_spec("daphnet_fog").node_semantics.startswith(
        "three_native_body_worn"
    )
    assert dataset_spec("hydraulic").node_semantics == (
        "six_native_pressure_sensors_without_measured_radio_topology"
    )
    assert dataset_spec("freiburg_weather").node_semantics.endswith(
        "coordinates_and_lcz_but_no_radio_topology"
    )
    assert dataset_spec("lora_gateway").node_semantics.startswith(
        "three_passive_lora_gateways"
    )
    assert dataset_spec("aerpaw").node_semantics.endswith("not_peer_nodes")


def test_probe_rejects_partial_dataset_and_fails_with_actionable_paths(
    tmp_path: Path,
) -> None:
    _touch(
        tmp_path
        / "pamap2"
        / "PAMAP2_Dataset"
        / "Protocol"
        / "subject101.dat"
    )
    report = probe_dataset("pamap2", tmp_path)
    assert not report.available
    assert report.missing == ("raw_recordings",)
    assert "at least 9 matches" in report.explain()
    assert "pamap2/_downloads/pamap2+physical+activity+monitoring.zip" in report.explain()

    with pytest.raises(DatasetUnavailableError, match="PAMAP2.*raw_recordings"):
        require_dataset("pamap2", tmp_path)


def test_missing_root_does_not_fall_back_to_an_unrelated_machine_path(
    tmp_path: Path,
) -> None:
    explicit_missing = tmp_path / "does-not-exist"
    report = probe_dataset("opportunity", explicit_missing)
    assert report.data_root == explicit_missing
    assert not report.available
    assert str(explicit_missing) in report.explain()


def test_unknown_dataset_fails_clear() -> None:
    with pytest.raises(KeyError, match="unknown dataset.*available"):
        dataset_spec("not-a-dataset")
