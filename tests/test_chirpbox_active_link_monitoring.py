from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
from pathlib import Path

import pytest
import yaml

from autorole.data.chirpbox import (
    EXPECTED_HEADER,
    MATRIX_ORIENTATION,
    load_chirpbox_task,
    load_chirpbox_trace,
)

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


def _fixture_source(tmp_path: Path) -> tuple[Path, dict]:
    config = _load(TASK)
    target = tmp_path / "chirpbox_outdoor_lora/_downloads/fixture.csv"
    target.parent.mkdir(parents=True)
    matrix = [[0.0 for _ in range(21)] for _ in range(21)]
    matrix[2][3] = 75.0

    def row(local_time: str, utc: int, *, sf: int = 7, link: str | None = None) -> dict:
        value = {name: "0" for name in EXPECTED_HEADER}
        value.update(
            {
                "utc": str(utc),
                "time": local_time,
                "sf": str(sf),
                "channel": "480000",
                "tx_power": "0",
                "payload_len": "8",
                "node_temperature": repr(list(range(21))),
                "node_link": repr(matrix) if link is None else link,
            }
        )
        return value

    with target.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=EXPECTED_HEADER)
        writer.writeheader()
        writer.writerow(row("2021-05-04 00:00:00", 1620057600))
        writer.writerow(row("2021-06-20 00:00:00", 1624118400))
        writer.writerow(row("2021-06-21 00:00:00", 1624204800, sf=8, link="poison"))
        writer.writerow(row("2021-08-02 00:00:00", 1627833600, link="poison"))
    data = target.read_bytes()
    config["source"]["file"].update(
        {
            "destination": "_downloads/fixture.csv",
            "bytes": len(data),
            "upstream_md5": hashlib.md5(data).hexdigest(),  # noqa: S324 - upstream identity parity
            "local_sha256": hashlib.sha256(data).hexdigest(),
        }
    )
    return target, config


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
    assert artifact["local_sha256"] == (
        "d9545f49179c9bef8c6aee4dae90a32ee6af9e90da2c550039366873c25f479a"
    )
    assert load_chirpbox_task(TASK) == task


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


def test_loader_opens_only_fit_select_and_preserves_transmitter_columns(tmp_path: Path) -> None:
    _, config = _fixture_source(tmp_path)

    trace = load_chirpbox_trace(tmp_path, config)

    assert trace.steps == 2
    assert trace.phases == ("fit", "mechanism_select")
    assert trace.metadata["source_rows"] == 4
    assert trace.metadata["fixed_stratum_rows"] == 3
    assert trace.metadata["matrix_orientation"] == MATRIX_ORIENTATION
    assert trace.transmitter_column(0, 3)[2] == pytest.approx(0.75)
    assert trace.prr_receiver_by_transmitter[0, 3, 2] == 0.0
    assert trace.temperatures_c[1].tolist() == list(range(21))


def test_loader_rejects_later_range_and_identity_drift(tmp_path: Path) -> None:
    target, config = _fixture_source(tmp_path)
    with pytest.raises(ValueError, match="cannot open a later"):
        load_chirpbox_trace(tmp_path, config, range_names=("development_replication",))

    target.write_text(target.read_text(encoding="utf-8") + "tamper", encoding="utf-8")
    with pytest.raises(ValueError, match="size mismatch"):
        load_chirpbox_trace(tmp_path, config)


def test_boundary_files_remain_small() -> None:
    for path in (
        SOURCE_CATALOG,
        TASK,
        ROOT / "src/autorole/data/chirpbox.py",
        Path(__file__),
    ):
        assert len(path.read_text(encoding="utf-8").splitlines()) < 600
