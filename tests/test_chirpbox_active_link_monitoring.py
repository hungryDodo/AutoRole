from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE_CATALOG = ROOT / "configs/datasets/sources.yaml"
TASK = ROOT / "configs/tasks/chirpbox_active_link_monitoring.yaml"
DOWNLOADER = ROOT / "scripts/data/download_datasets.py"

_SPEC = importlib.util.spec_from_file_location("chirpbox_download_datasets", DOWNLOADER)
assert _SPEC is not None and _SPEC.loader is not None
download_datasets = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(download_datasets)


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_source_identity_and_license_are_pinned() -> None:
    catalog = _load(SOURCE_CATALOG)["datasets"]["chirpbox_outdoor_lora"]
    task = _load(TASK)
    source = task["source"]
    artifact = source["file"]

    assert catalog["access"] == "deferred_selective"
    assert catalog["files"] == []
    assert catalog["source_page"] == "https://zenodo.org/records/5519683"
    assert "CC BY 4.0" in catalog["rights_note"]
    assert source["zenodo_record"] == 5519683
    assert source["dataset_doi"] == "10.5281/zenodo.5519683"
    assert source["paper_doi"] == "10.1145/3485730.3493696"
    assert artifact["bytes"] == 541_073_994
    assert artifact["upstream_md5"] == "4b70b72ce2dcbb9051bd98432abacffe"
    assert artifact["local_sha256"] == "pending_acquisition"


def test_time_task_and_measured_action_boundaries_are_frozen() -> None:
    task = _load(TASK)

    assert task["stratum"] == {
        "spreading_factor": 7,
        "channel_khz": 480000,
        "tx_power_dbm": 0,
        "payload_bytes": 8,
        "rationale": "publication_analyzes_connectivity_and_temperature_at_this_fixed_phy",
    }
    assert task["split"]["fit"]["stop"] == "2021-06-15 00:00:00"
    assert task["split"]["mechanism_select"] == {
        "start": "2021-06-15 00:00:00",
        "stop": "2021-07-15 00:00:00",
    }
    assert task["first_profile"]["open_ranges"] == ["fit", "mechanism_select"]
    assert task["task"]["report_budget_k"] == 4
    assert task["task"]["work"]["tx_probe_packets_per_selected_source"] == 20
    assert task["task"]["work"]["receiver_windows_per_probe"] == 20
    assert "current PRR" in task["task"]["decision_cut"]
    assert "native_individual_packet_outcomes" in task["claim_boundary"]["unsupported"]


def test_generic_downloader_cannot_open_chirpbox(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    catalog = _load(SOURCE_CATALOG)["datasets"]["chirpbox_outdoor_lora"]
    monkeypatch.setattr(
        download_datasets.requests,
        "get",
        lambda *args, **kwargs: pytest.fail("deferred source attempted network access"),
    )
    args = argparse.Namespace(dry_run=False, verify_only=False, force=False)

    result = download_datasets.process_dataset("chirpbox_outdoor_lora", catalog, tmp_path, args)

    assert result["status"] == "manual_required"
    assert list(tmp_path.iterdir()) == []


def test_boundary_files_remain_small() -> None:
    for path in (SOURCE_CATALOG, TASK, Path(__file__)):
        assert len(path.read_text(encoding="utf-8").splitlines()) < 600
