from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest

from autorole.data.uwa_underground_farm import (
    LOGGER_HEADER,
    RX2_CHANNEL_HEADER,
    RX2_MEASUREMENT_HEADER,
    load_joint_source,
    profile_joint_source,
)


ROOT = Path(__file__).resolve().parents[1]


def _write(path: Path, header: tuple[str, ...], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as sink:
        writer = csv.writer(sink)
        writer.writerow(header)
        writer.writerows(rows)


def _logger(index: int, timestamp: str, station: int, packet: int, sensor: int) -> list[object]:
    values: list[object] = [index, timestamp, station, packet, 9.5]
    for slot in range(1, 9):
        values.extend(([float(sensor), 20.0 + sensor] if slot == sensor else ["NA", "NA"]))
    values.extend([100, -90, -100, 10, -90])
    return values


def _fixture(root: Path) -> None:
    _write(root / "loggerClean.csv", LOGGER_HEADER, [
        _logger(1, "20180910000000", 1, 10, 1),
        _logger(2, "20180910001000", 4, 5001, 8),
        _logger(3, "20180910002000", 4, 1, 1),
        _logger(4, "20180910003000", 2, 20, 5),
        _logger(5, "20180910004000", 3, 30, 1),
        _logger(6, "20180910005000", 5, 40, 1),
    ])
    measurement_rows = []
    channel_rows = []
    specs = [
        (1, 1536450000, 1, 10, 1), (2, 1536450600, 4, 5001, 8),
        (3, 1536451200, 4, 1, 1), (4, 1536451800, 2, 20, 5),
        (5, 1536452400, 3, 30, 1), (6, 1536453000, 5, 40, 1),
    ]
    for index, epoch, station, packet, sensor in specs:
        text = __import__("datetime").datetime.fromtimestamp(
            epoch, __import__("datetime").timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
        plain = text.replace("T", " ").removesuffix("Z")
        measurement_rows.append([index, text, epoch, station, sensor, float(sensor), 20.0 + sensor, plain])
        channel_rows.append([index, text, epoch, station, packet, -90, -100, 10, plain, -90])
    extra_epoch = 1536453600
    extra_text = __import__("datetime").datetime.fromtimestamp(
        extra_epoch, __import__("datetime").timezone.utc
    ).strftime("%Y-%m-%dT%H:%M:%SZ")
    measurement_rows.append([7, extra_text, extra_epoch, 1, 1, 1.0, 21.0, "2018-09-09 01:20:00"])
    channel_rows.append([7, extra_text, extra_epoch, "NA", 99, -80, -90, 10, "2018-09-09 01:20:00", -80])
    _write(root / "Rx2measurementClean.csv", RX2_MEASUREMENT_HEADER, measurement_rows)
    _write(root / "Rx2channelClean.csv", RX2_CHANNEL_HEADER, channel_rows)


def test_public_packet_identity_joins_across_clock_domains_and_reset(tmp_path: Path) -> None:
    _fixture(tmp_path)
    source = load_joint_source(tmp_path)
    assert [row.segment for row in source.receiver2 if row.station == 4] == [0, 1]
    assert source.receiver2_metadata.invalid_channel_station_rows == 1
    assert source.receiver2_metadata.measurement_only_keys == 1
    result = profile_joint_source(source, minimum_common_keys=6)
    assert result["join"]["common_packet_keys"] == 6
    assert result["join"]["exact_payload_rate"] == 1.0
    assert result["join"]["cross_receiver_exact_timestamp_matches"] == 0
    assert result["decision"] == "ADMIT_STATION_PACKET_JOIN_FOR_BOUNDED_DEVELOPMENT"


def test_schema_drift_fails_closed(tmp_path: Path) -> None:
    _fixture(tmp_path)
    text = (tmp_path / "loggerClean.csv").read_text(encoding="utf-8")
    (tmp_path / "loggerClean.csv").write_text(text.replace("BatteryV", "Battery"), encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        load_joint_source(tmp_path)


def test_one_second_source_rounding_is_counted_but_larger_drift_is_rejected(
    tmp_path: Path,
) -> None:
    _fixture(tmp_path)
    path = tmp_path / "Rx2channelClean.csv"
    text = path.read_text(encoding="utf-8")
    text = text.replace("2018-09-08T23:40:00Z", "2018-09-08T23:39:59Z", 1)
    path.write_text(text, encoding="utf-8")
    source = load_joint_source(tmp_path)
    assert source.receiver2_metadata.channel_timestamp_rounding_rows == 1
    path.write_text(text.replace("23:39:59Z", "23:39:58Z", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="exceeds one-second"):
        load_joint_source(tmp_path)


def test_duplicate_packet_identity_fails_closed(tmp_path: Path) -> None:
    _fixture(tmp_path)
    lines = (tmp_path / "loggerClean.csv").read_text(encoding="utf-8").splitlines()
    duplicate = "7," + lines[1].split(",", 1)[1]
    (tmp_path / "loggerClean.csv").write_text("\n".join([*lines, duplicate]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate UWA public packet identity"):
        load_joint_source(tmp_path)


def test_readiness_cli_default_does_not_open_source_or_write(tmp_path: Path) -> None:
    absent = tmp_path / "absent"
    process = subprocess.run(
        [sys.executable, "scripts/data/run_uwa_underground_farm_readiness.py", "--data-root", str(absent)],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    result = json.loads(process.stdout)
    assert result["ready"] is True
    assert result["actual"] is False
    assert result["opens_source"] is False
    assert result["writes_output"] is False
    assert not absent.exists()


def test_readiness_runner_resolves_relative_script_path() -> None:
    script = ROOT / "scripts/data/run_uwa_underground_farm_readiness.py"
    assert str(script.resolve().relative_to(ROOT)) == (
        "scripts/data/run_uwa_underground_farm_readiness.py"
    )
