import subprocess
import sys

import yaml

import numpy as np

from autorole.data.uci_hydraulic import load_uci_hydraulic_dataset


def _run_script(args):
    return subprocess.run(args, text=True, capture_output=True, check=False)


def test_prepare_intel_lab_missing_data_is_clean(tmp_path):
    result = _run_script([
        sys.executable,
        "scripts/prepare_intel_lab.py",
        "--raw-dir",
        str(tmp_path / "missing_intel"),
    ])

    assert result.returncode == 2
    assert "No Intel Lab data file found" in result.stderr
    assert "Traceback" not in result.stderr


def test_prepare_lwsndr_missing_data_is_clean():
    result = _run_script([sys.executable, "scripts/prepare_lwsndr.py"])

    assert result.returncode == 2
    assert "No converted LWSNDR CSV found" in result.stderr
    assert "Traceback" not in result.stderr


def test_dataset_source_manifest_pins_automatic_downloads():
    datasets = yaml.safe_load(open("configs/datasets/sources.yaml", encoding="utf-8"))["datasets"]

    automatic = (
        "intel",
        "lwsndr",
        "uci_hydraulic",
        "indoor_fire",
        "industrial_fire",
        "kaist_vibration",
        "metropt3",
        "opportunity",
    )
    for name in automatic:
        assert datasets[name]["access"] == "automatic"
        for source in datasets[name]["files"]:
            assert source["url"].startswith("https://")
            assert len(source["sha256"]) == 64


def test_dataset_downloader_has_write_free_dry_run(tmp_path):
    result = _run_script(
        [
            sys.executable,
            "scripts/download_datasets.py",
            "--dataset",
            "intel",
            "--root",
            str(tmp_path / "raw"),
            "--dry-run",
        ]
    )

    assert result.returncode == 0
    assert '"status": "dry_run"' in result.stdout
    assert not (tmp_path / "raw").exists()


def test_uci_hydraulic_loader_uses_native_pressure_nodes_and_group_safe_splits(tmp_path):
    root = tmp_path / "uci_hydraulic" / "raw"
    root.mkdir(parents=True)
    profile = np.asarray(
        [
            [100, 100, 0, 130, 0],
            [100, 100, 1, 130, 0],
            [100, 100, 0, 130, 0],
            [100, 100, 1, 130, 0],
            [100, 100, 0, 130, 0],
            [100, 100, 1, 130, 0],
        ],
        dtype=np.int64,
    )
    np.savetxt(root / "profile.txt", profile, fmt="%d", delimiter="\t")
    for sensor_index in range(1, 7):
        values = np.arange(36, dtype=np.float32).reshape(6, 6) + sensor_index
        np.savetxt(root / f"PS{sensor_index}.txt", values, delimiter="\t")

    data = load_uci_hydraulic_dataset(tmp_path, steps_per_cycle=3)

    assert data.x.shape == (18, 6, 1)
    assert data.metadata["node_construction"] == "native_homogeneous_pressure_sensors"
    assert data.metadata["sequence_reset_indices"] == [0, 3, 6, 9, 12, 15]
    assert data.edge_index is None and data.coords is None
    split_groups = [set(data.metadata["split_groups"][name]) for name in ("train", "val", "test")]
    assert split_groups[0].isdisjoint(split_groups[1])
    assert split_groups[0].isdisjoint(split_groups[2])
    assert split_groups[1].isdisjoint(split_groups[2])
