from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest
import yaml

from autorole.data.metropt3 import (
    ANALOGUE_CHANNELS,
    ARCHIVE_SHA256,
    CHANNELS,
    CSV_MEMBER,
    DESCRIPTION_MEMBER,
    DESCRIPTION_SHA256,
    DIGITAL_CHANNELS,
    NORMALIZATION_PROFILE,
    OFFICIAL_DATA_SHAPE,
    OFFICIAL_TRAIN_SPLIT_SHA256,
    OFFICIAL_TRANSFORM_SHA256,
    load_metropt3_dataset,
    validate_metropt3_semantic_contract,
)
from autorole.data.types import (
    normalization_transform_sha256,
    save_sensor_graph,
    seal_normalization_stats,
)
from autorole.data.virtual_views import CausalVirtualViewConfig, virtualize_sensor_node
from autorole.graph.topology import edge_index_to_topology, is_connected
from autorole.models.sensor_quantization import (
    build_affine_q7_sensor_contract,
    quantize_raw_sensor_q7,
)
from autorole.sim.data_replay import build_replay_segments
from autorole.tasks.temporal_multitask import build_temporal_multitask
from autorole.train.checkpoints import processed_fingerprint


def _fixture_archive(root: Path) -> Path:
    archive = root / "metropt3" / "_downloads" / "metropt_3_dataset.zip"
    archive.parent.mkdir(parents=True)
    timestamps = (
        "2020-02-01 00:00:00",
        "2020-02-01 00:00:10",
        "2020-02-01 00:00:40",
        "2020-03-01 00:00:00",
        "2020-04-18 12:00:00",
        "2020-05-01 00:00:00",
        "2020-05-29 23:30:00",
        "2020-05-30 05:59:50",
    )
    values = {
        channel: np.arange(len(timestamps), dtype=np.float32) * 10 + index
        for index, channel in enumerate(CHANNELS)
    }
    for index, channel in enumerate(DIGITAL_CHANNELS):
        values[channel] = (np.arange(len(timestamps)) + index) % 2
    values["TP2"] = values["TP2"].astype(object)
    values["TP2"][4] = "missing"
    frame = pd.DataFrame({"timestamp": timestamps, **values})
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("MetroPT3(AirCompressor).csv", frame.to_csv(index=False))
        bundle.writestr("Data Description_Metro.pdf", b"%PDF-fixture")
    return archive


def test_metropt3_source_is_hash_pinned_without_csv_extraction() -> None:
    sources = yaml.safe_load(
        Path("configs/datasets/sources.yaml").read_text(encoding="utf-8")
    )["datasets"]["metropt3"]
    archive = sources["files"][0]

    assert sources["access"] == "automatic"
    assert archive["sha256"] == (
        "aab991a970e58210de853bb8078ce0e63abb4d9412fdc5c79792dae3d8e1721a"
    )
    assert archive["destination"].startswith("_downloads/")
    assert "extract" not in archive


def test_metropt3_loader_preserves_one_apu_and_split_provenance(tmp_path: Path) -> None:
    _fixture_archive(tmp_path)
    data = load_metropt3_dataset(tmp_path)

    assert data.x.shape == (8, 1, len(CHANNELS))
    assert data.node_ids == ["MetroPT3_APU"]
    assert data.edge_index is None and data.coords is None
    assert data.metadata["node_construction"].startswith("one_physical_apu")
    assert data.metadata["task_scope"].endswith("not_vibration")
    assert data.metadata["missing_count_by_channel"]["TP2"] == 1
    assert data.mask[4, 0, 0] == 0 and data.x[4, 0, 0] == 0
    assert data.labels["event"][:, 0].tolist() == [0, 0, 0, 0, 1, 0, 1, 1]
    assert data.labels["failure_id"].tolist() == [0, 0, 0, 0, 1, 0, 2, 2]
    assert data.split.train.tolist() == [0, 1, 2]
    assert data.split.val.tolist() == [3, 4]
    assert data.split.test.tolist() == [5, 6, 7]
    assert data.metadata["sequence_reset_indices"] == [0, 2, 3, 4, 5, 6, 7]
    split_groups = [
        set(data.metadata["split_groups"][name])
        for name in ("train", "val", "test")
    ]
    assert split_groups[0].isdisjoint(split_groups[1])
    assert split_groups[0].isdisjoint(split_groups[2])
    assert split_groups[1].isdisjoint(split_groups[2])
    assert data.normalization.mean[0] == pytest.approx(10.0)
    assert tuple(ANALOGUE_CHANNELS) == (
        "TP2",
        "TP3",
        "H1",
        "DV_pressure",
        "Reservoirs",
        "Motor_current",
        "Oil_temperature",
    )
    assert tuple(DIGITAL_CHANNELS) == tuple(CHANNELS[7:])
    assert data.normalization.mean[CHANNELS.index("COMP")] == pytest.approx(0.5)
    assert data.normalization.std[CHANNELS.index("COMP")] == pytest.approx(1.0)
    contract = data.normalization.contract
    assert contract["profile"] == "mixed_analogue_binary_q7_v1"
    assert len(contract["semantic_source"]["document_sha256"]) == 64
    assert contract["digital_transform"]["q7_codes"] == [-64, 64]
    sensor_contract = build_affine_q7_sensor_contract(data)
    raw_digital = np.tile(np.asarray([[0.0], [1.0]], dtype=np.float32), (1, len(CHANNELS)))
    quantized = quantize_raw_sensor_q7(raw_digital, sensor_contract)
    for channel in DIGITAL_CHANNELS:
        index = CHANNELS.index(channel)
        assert quantized[:, index].tolist() == [-64, 64]
    assert data.metadata["source"]["retention"].endswith("no_extracted_csv_duplicate")
    segments = build_replay_segments(data, split="train")
    assert [segment.indices for segment in segments] == [(0, 1), (2,)]
    multitask = build_temporal_multitask(data, split="train", seed=23)
    assert multitask.provenance["segments"] == 2
    assert int(multitask.forecast_mask.sum()) == len(CHANNELS)


def test_metropt3_archive_hash_is_fail_closed(tmp_path: Path) -> None:
    _fixture_archive(tmp_path)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_metropt3_dataset(tmp_path, expected_archive_sha256="0" * 64)


def test_metropt3_semantic_contract_and_processed_fingerprint_are_deterministic(
    tmp_path: Path,
) -> None:
    _fixture_archive(tmp_path)
    semantic = load_metropt3_dataset(tmp_path)
    contract = deepcopy(semantic.normalization.contract)
    assert contract["transform_sha256"] == normalization_transform_sha256(
        semantic.normalization
    )
    publisher = contract["semantic_schema"]["publisher_feature_order"]
    storage = contract["semantic_schema"]["storage_channel_order"]
    assert publisher[5] == {"ordinal": 6, "name": "Motor_current"}
    assert publisher[6] == {"ordinal": 7, "name": "Oil_temperature"}
    assert storage[5] == {"index": 5, "name": "Oil_temperature"}
    assert storage[6] == {"index": 6, "name": "Motor_current"}

    first = tmp_path / "semantic_first"
    second = tmp_path / "semantic_second"
    save_sensor_graph(semantic, first)
    save_sensor_graph(semantic, second)
    assert processed_fingerprint(first) == processed_fingerprint(second)

    legacy = load_metropt3_dataset(tmp_path)
    legacy.fit_normalization(method="standard_zscore")
    legacy_path = tmp_path / "legacy"
    save_sensor_graph(legacy, legacy_path)
    assert processed_fingerprint(legacy_path) != processed_fingerprint(first)


@pytest.mark.parametrize(
    "tamper",
    [
        lambda data: data.normalization.mean.__setitem__(0, 123.0),
        lambda data: data.normalization.contract.__setitem__("transform_sha256", "0" * 64),
        lambda data: data.normalization.contract.__setitem__(
            "semantic_schema_sha256", "0" * 64
        ),
        lambda data: data.normalization.contract["digital_transform"].__setitem__(
            "q7_codes", [-63, 64]
        ),
    ],
)
def test_metropt3_affine_contract_rejects_normalization_tampering(
    tmp_path: Path, tamper
) -> None:
    _fixture_archive(tmp_path)
    data = load_metropt3_dataset(tmp_path)
    tamper(data)
    with pytest.raises(ValueError):
        build_affine_q7_sensor_contract(data)


def test_metropt3_official_metadata_prevents_profile_downgrade_and_reseal(
    tmp_path: Path,
) -> None:
    _fixture_archive(tmp_path)
    data = load_metropt3_dataset(tmp_path)
    data.metadata["source"]["archive_sha256"] = ARCHIVE_SHA256
    data.normalization.mean[0] = 123.0
    data.normalization.contract["profile"] = "mixed_analogue_binary_q7_v1"
    seal_normalization_stats(data.normalization)
    with pytest.raises(ValueError):
        build_affine_q7_sensor_contract(data)


def test_metropt3_official_profile_and_unknown_profile_fail_closed(
    tmp_path: Path,
) -> None:
    _fixture_archive(tmp_path)
    with pytest.raises(ValueError, match="pinned archive"):
        load_metropt3_dataset(
            tmp_path, normalization_profile="metropt3_semantics_q7_v1"
        )
    with pytest.raises(ValueError, match="unsupported MetroPT normalization profile"):
        load_metropt3_dataset(tmp_path, normalization_profile="unknown")


@pytest.mark.parametrize(
    "tamper",
    [
        lambda contract, metadata: contract.__setitem__(
            "transform_sha256", "1" * 64
        ),
        lambda contract, metadata: contract.__setitem__(
            "train_split_sha256", "1" * 64
        ),
        lambda contract, metadata: metadata["source"].__setitem__(
            "archive_member", "evil.csv"
        ),
        lambda contract, metadata: metadata.__setitem__("split_protocol", "evil"),
    ],
)
def test_metropt3_official_profile_rejects_resigned_or_relabelled_contracts(
    tmp_path: Path, tamper
) -> None:
    _fixture_archive(tmp_path)
    fixture = load_metropt3_dataset(tmp_path)
    contract = deepcopy(fixture.normalization.contract)
    metadata = deepcopy(fixture.metadata)
    contract.update(
        {
            "profile": NORMALIZATION_PROFILE,
            "train_split_sha256": OFFICIAL_TRAIN_SPLIT_SHA256,
            "transform_sha256": OFFICIAL_TRANSFORM_SHA256,
            "semantic_source": {
                "archive_sha256": ARCHIVE_SHA256,
                "document_member": DESCRIPTION_MEMBER,
                "document_sha256": DESCRIPTION_SHA256,
            },
        }
    )
    metadata.update(
        {
            "source": {
                "archive_sha256": ARCHIVE_SHA256,
                "archive_member": CSV_MEMBER,
                "retention": (
                    "verified_official_zip_read_directly_no_extracted_csv_duplicate"
                ),
            },
            "node_construction": "one_physical_apu_device_with_fifteen_local_channels",
            "split_protocol": "february_train_march_april_validation_may_onward_test",
            "normalization_fit_split": "train_only_february",
            "publisher_claimed_sampling_hz": 1.0,
            "observed_median_period_seconds": 10.0,
        }
    )
    validate_metropt3_semantic_contract(
        contract, list(CHANNELS), metadata, OFFICIAL_DATA_SHAPE
    )
    tamper(contract, metadata)
    with pytest.raises(ValueError):
        validate_metropt3_semantic_contract(
            contract, list(CHANNELS), metadata, OFFICIAL_DATA_SHAPE
        )


def test_metropt3_optional_views_are_causal_connected_and_nonphysical(
    tmp_path: Path,
) -> None:
    _fixture_archive(tmp_path)
    source = load_metropt3_dataset(tmp_path)
    config = CausalVirtualViewConfig(
        num_nodes=5,
        max_lag=2,
        noise_std=0.0,
        gain_min=1.0,
        gain_max=1.0,
        topology_kind="random_connected",
        max_neighbors=4,
        seed=23,
    )
    virtual = virtualize_sensor_node(source, 0, config, source_fingerprint="fixture")

    assert virtual.x.shape == (8, 5, len(CHANNELS))
    assert virtual.metadata["group_provenance"].startswith("derived_from")
    assert "groups_by_time" not in virtual.metadata
    assert virtual.metadata["node_construction"].endswith("not_physical_sensors")
    assert virtual.metadata["topology_claim"].startswith("communication_domain")
    topology = edge_index_to_topology(
        virtual.edge_index, 5, 4, virtual.edge_weight
    )
    assert is_connected(topology)
    for reset in source.metadata["sequence_reset_indices"]:
        for node, lag in enumerate(virtual.metadata["virtual_lags"]):
            assert not virtual.mask[reset : reset + lag, node].any()


def test_metropt3_preprocess_cli_uses_existing_entrypoint(tmp_path: Path) -> None:
    _fixture_archive(tmp_path)
    output = tmp_path / "processed"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/data/preprocess_data.py",
            "--dataset",
            "metropt3",
            "--data-root",
            str(tmp_path),
            "--out",
            str(output),
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "x=(8, 1, 15)" in result.stdout
    assert (output / "data.npz").is_file()
    assert (output / "metadata.json").is_file()

    refused = subprocess.run(
        [
            sys.executable,
            "scripts/data/virtualize_timeseries.py",
            "--processed",
            str(output),
            "--nodes",
            "8",
            "--out",
            str(tmp_path / "virtual"),
            "--max-dense-bytes",
            "1",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert refused.returncode == 2
    assert "--allow-large-materialization" in refused.stderr
    assert not (tmp_path / "virtual").exists()
