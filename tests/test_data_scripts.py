import subprocess
import sys

import yaml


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

    assert datasets["intel"]["access"] == "automatic"
    assert datasets["lwsndr"]["access"] == "automatic"
    for name in ("intel", "lwsndr"):
        for source in datasets[name]["files"]:
            assert source["url"].startswith("https://")
            assert len(source["sha256"]) == 64
    assert datasets["indoor_fire"]["access"] == "manual"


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
