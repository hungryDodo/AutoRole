"""Strict parsing and development-only packet-identity profiling for UWA farm data."""

from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np


LOGGER_HEADER = (
    "", "Timestamp", "SensorID", "PktID", "BatteryV",
    "SM1", "Temp1", "SM2", "Temp2", "SM3", "Temp3", "SM4", "Temp4",
    "SM5", "Temp5", "SM6", "Temp6", "SM7", "Temp7", "SM8", "Temp8",
    "Checksum", "Rawrssi", "NoiseFloor", "SignalToNoiseRatio", "RealRSSI",
)
RX2_MEASUREMENT_HEADER = (
    "", "timestampStr", "timestampUnix", "StationID", "SensorID",
    "WaterContent", "Temperature", "Timestamp",
)
RX2_CHANNEL_HEADER = (
    "", "timestampStr", "timestampUnix", "StationID", "PktID", "Rawrssi",
    "NoiseFloor", "SignalToNoiseRatio", "Timestamp", "RealRSSI",
)
STATIONS = (1, 2, 3, 4, 5)


@dataclass(frozen=True)
class Measurement:
    sensor: int
    water_content: float | None
    temperature: float | None


@dataclass(frozen=True)
class ReceiverPacket:
    receiver: int
    station: int
    packet_id: int
    timestamp_seconds: int
    payload: tuple[Measurement, ...]
    raw_rssi: float
    noise_floor: float
    signal_to_noise_ratio: float
    real_rssi: float
    segment: int = 0

    @property
    def key(self) -> tuple[int, int, int]:
        return (self.station, self.segment, self.packet_id)


@dataclass(frozen=True)
class Receiver2Load:
    packets: tuple[ReceiverPacket, ...]
    measurement_packet_keys: int
    measurement_rows: int
    measurement_only_keys: int
    invalid_channel_station_rows: int
    measurement_timestamp_rounding_rows: int
    channel_timestamp_rounding_rows: int


@dataclass(frozen=True)
class JointLoad:
    receiver1: tuple[ReceiverPacket, ...]
    receiver2: tuple[ReceiverPacket, ...]
    receiver2_metadata: Receiver2Load


def _header(reader: csv.DictReader, expected: tuple[str, ...], name: str) -> None:
    if tuple(reader.fieldnames or ()) != expected:
        raise ValueError(f"unexpected {name} header: {reader.fieldnames}")


def _float(value: str) -> float | None:
    if value in ("", "NA"):
        return None
    parsed = float(value)
    if not np.isfinite(parsed):
        raise ValueError("non-finite UWA value")
    return parsed


def _row_index(row: dict[str, str], expected: int, name: str) -> None:
    if int(row[""]) != expected:
        raise ValueError(f"non-consecutive {name} row index")


def _segment(packets: Iterable[ReceiverPacket]) -> tuple[ReceiverPacket, ...]:
    output = []
    for station in STATIONS:
        prior = None
        segment = 0
        rows = sorted((row for row in packets if row.station == station), key=lambda row: row.timestamp_seconds)
        for row in rows:
            if prior is not None and row.packet_id < prior:
                segment += 1
            output.append(replace(row, segment=segment))
            prior = row.packet_id
    keys = [row.key for row in output]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate UWA public packet identity after reset segmentation")
    return tuple(output)


def parse_logger(path: Path) -> tuple[ReceiverPacket, ...]:
    packets = []
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        _header(reader, LOGGER_HEADER, "logger")
        for index, row in enumerate(reader, 1):
            _row_index(row, index, "logger")
            station = int(row["SensorID"])
            if station not in STATIONS:
                raise ValueError("invalid logger station")
            timestamp = int(
                datetime.strptime(row["Timestamp"], "%Y%m%d%H%M%S")
                .replace(tzinfo=timezone.utc).timestamp()
            )
            payload = tuple(
                Measurement(sensor, _float(row[f"SM{sensor}"]), _float(row[f"Temp{sensor}"]))
                for sensor in range(1, 9)
                if row[f"SM{sensor}"] not in ("", "NA") or row[f"Temp{sensor}"] not in ("", "NA")
            )
            packets.append(ReceiverPacket(
                receiver=1, station=station, packet_id=int(row["PktID"]),
                timestamp_seconds=timestamp, payload=payload,
                raw_rssi=float(row["Rawrssi"]), noise_floor=float(row["NoiseFloor"]),
                signal_to_noise_ratio=float(row["SignalToNoiseRatio"]),
                real_rssi=float(row["RealRSSI"]),
            ))
    return _segment(packets)


def _timestamp_difference(text: str, timestamp: int) -> int:
    parsed = datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    difference = int(parsed.timestamp()) - timestamp
    if abs(difference) > 1:
        raise ValueError("receiver-2 timestamp disagreement exceeds one-second rounding")
    return difference


def _parse_measurements(
    path: Path,
) -> tuple[dict[tuple[int, int], tuple[Measurement, ...]], int, int]:
    grouped: dict[tuple[int, int], list[Measurement]] = {}
    rows = 0
    rounding_rows = 0
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        _header(reader, RX2_MEASUREMENT_HEADER, "receiver-2 measurement")
        for index, row in enumerate(reader, 1):
            _row_index(row, index, "receiver-2 measurement")
            station = int(row["StationID"])
            sensor = int(row["SensorID"])
            timestamp = int(row["timestampUnix"])
            rounding_rows += int(_timestamp_difference(row["timestampStr"], timestamp) != 0)
            if station not in STATIONS or sensor not in range(1, 9):
                raise ValueError("invalid receiver-2 measurement identity")
            grouped.setdefault((station, timestamp), []).append(
                Measurement(sensor, _float(row["WaterContent"]), _float(row["Temperature"]))
            )
            rows += 1
    result = {}
    for key, values in grouped.items():
        ordered = tuple(sorted(values, key=lambda value: value.sensor))
        if len({value.sensor for value in ordered}) != len(ordered):
            raise ValueError("duplicate receiver-2 sensor within packet")
        result[key] = ordered
    return result, rows, rounding_rows


def parse_receiver2(measurement_path: Path, channel_path: Path) -> Receiver2Load:
    measurements, measurement_rows, measurement_rounding = _parse_measurements(measurement_path)
    packets = []
    invalid_station = 0
    channel_rounding = 0
    matched_keys = set()
    with channel_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        _header(reader, RX2_CHANNEL_HEADER, "receiver-2 channel")
        for index, row in enumerate(reader, 1):
            _row_index(row, index, "receiver-2 channel")
            if row["StationID"] in ("", "NA"):
                invalid_station += 1
                continue
            station = int(row["StationID"])
            timestamp = int(row["timestampUnix"])
            channel_rounding += int(_timestamp_difference(row["timestampStr"], timestamp) != 0)
            key = (station, timestamp)
            if station not in STATIONS or key not in measurements:
                raise ValueError("valid receiver-2 channel lacks a measurement payload")
            if key in matched_keys:
                raise ValueError("duplicate receiver-2 channel packet time")
            matched_keys.add(key)
            packets.append(ReceiverPacket(
                receiver=2, station=station, packet_id=int(row["PktID"]),
                timestamp_seconds=timestamp, payload=measurements[key],
                raw_rssi=float(row["Rawrssi"]), noise_floor=float(row["NoiseFloor"]),
                signal_to_noise_ratio=float(row["SignalToNoiseRatio"]),
                real_rssi=float(row["RealRSSI"]),
            ))
    return Receiver2Load(
        packets=_segment(packets), measurement_packet_keys=len(measurements),
        measurement_rows=measurement_rows,
        measurement_only_keys=len(set(measurements) - matched_keys),
        invalid_channel_station_rows=invalid_station,
        measurement_timestamp_rounding_rows=measurement_rounding,
        channel_timestamp_rounding_rows=channel_rounding,
    )


def load_joint_source(root: Path) -> JointLoad:
    receiver1 = parse_logger(root / "loggerClean.csv")
    receiver2 = parse_receiver2(root / "Rx2measurementClean.csv", root / "Rx2channelClean.csv")
    return JointLoad(receiver1, receiver2.packets, receiver2)


def _sensor_regimes(packets: tuple[ReceiverPacket, ...]) -> dict[str, dict]:
    result = {}
    for station in STATIONS:
        rows = [row for row in packets if row.station == station]
        sensors = sorted({value.sensor for row in rows for value in row.payload})
        by_segment = {
            str(segment): sorted({value.sensor for row in rows if row.segment == segment for value in row.payload})
            for segment in sorted({row.segment for row in rows})
        }
        result[str(station)] = {"sensors": sensors, "sensors_by_segment": by_segment}
    return result


def profile_joint_source(source: JointLoad, *, minimum_common_keys: int = 30_000) -> dict:
    left = {row.key: row for row in source.receiver1}
    right = {row.key: row for row in source.receiver2}
    common = set(left) & set(right)
    exact_payload = sum(left[key].payload == right[key].payload for key in common)
    ranges = {}
    for station in STATIONS:
        for segment in sorted({row.segment for row in source.receiver2 if row.station == station}):
            packet_ids = [row.packet_id for row in source.receiver2 if row.station == station and row.segment == segment]
            ranges[(station, segment)] = (min(packet_ids), max(packet_ids))
    left_window = {
        key: row for key, row in left.items()
        if key[:2] in ranges and ranges[key[:2]][0] <= key[2] <= ranges[key[:2]][1]
    }
    union = set(left_window) | set(right)
    expected = {
        (station, segment, packet_id)
        for (station, segment), (low, high) in ranges.items()
        for packet_id in range(low, high + 1)
    }
    by_station = {}
    for station in STATIONS:
        local = {key for key in union if key[0] == station}
        both = local & set(left_window) & set(right)
        by_station[str(station)] = {
            "union_seen": len(local), "both": len(both),
            "receiver1_only": len((local & set(left_window)) - set(right)),
            "receiver2_only": len((local & set(right)) - set(left_window)),
        }
    offsets = np.asarray([left[key].timestamp_seconds - right[key].timestamp_seconds for key in common])
    timestamp_exact = int(np.count_nonzero(offsets == 0))
    sensor_regimes = _sensor_regimes(source.receiver2)
    identities = {(row.station, value.sensor) for row in source.receiver2 for value in row.payload}
    checks = {
        "station_roster_exact": sorted({row.station for row in source.receiver1 + source.receiver2}) == list(STATIONS),
        "every_valid_receiver2_channel_has_measurement": len(source.receiver2) + source.receiver2_metadata.invalid_channel_station_rows > 0,
        "common_public_packet_keys_meets_minimum": len(common) >= minimum_common_keys,
        "common_payload_exact_rate_one": exact_payload == len(common),
        "cross_receiver_timestamp_exact": timestamp_exact == len(common),
        "stable_exactly_24_station_port_identities": len(identities) == 24,
        "complete_transmitter_attempt_denominator": len(expected - union) == 0,
    }
    station_join_admitted = all((
        checks["station_roster_exact"], checks["common_public_packet_keys_meets_minimum"],
        checks["common_payload_exact_rate_one"],
    ))
    return {
        "rows": {
            "receiver1_valid_packets": len(source.receiver1),
            "receiver2_valid_packets": len(source.receiver2),
            "receiver2_measurement_rows": source.receiver2_metadata.measurement_rows,
            "receiver2_invalid_station_channel_rows": source.receiver2_metadata.invalid_channel_station_rows,
            "receiver2_measurement_only_packet_keys": source.receiver2_metadata.measurement_only_keys,
            "receiver2_measurement_timestamp_rounding_rows": source.receiver2_metadata.measurement_timestamp_rounding_rows,
            "receiver2_channel_timestamp_rounding_rows": source.receiver2_metadata.channel_timestamp_rounding_rows,
        },
        "join": {
            "public_key": ["station", "documented_reset_segment", "packet_id"],
            "common_packet_keys": len(common), "exact_payload_matches": exact_payload,
            "exact_payload_rate": exact_payload / len(common),
            "cross_receiver_exact_timestamp_matches": timestamp_exact,
            "logger_minus_receiver2_seconds_quantiles": np.quantile(offsets, [0, .01, .5, .99, 1]).tolist(),
        },
        "dual_receiver_window": {
            "union_seen_packets": len(union), "both_received": len(set(left_window) & set(right)),
            "receiver1_only": len(set(left_window) - set(right)),
            "receiver2_only": len(set(right) - set(left_window)),
            "integer_packet_ids_in_support": len(expected),
            "unseen_by_either_or_nontransmission": len(expected - union),
            "conditioning": "at_least_one_receiver_observed_packet",
        },
        "by_station": by_station,
        "sensor_identity": {
            "station_port_pairs": len(identities), "regimes": sensor_regimes,
            "official_physical_sensor_count": 24,
        },
        "checks": checks,
        "decision": (
            "ADMIT_STATION_PACKET_JOIN_FOR_BOUNDED_DEVELOPMENT"
            if station_join_admitted else "REJECT_STATION_PACKET_JOIN"
        ),
        "boundaries": {
            "sensor_level_stable_roster_admitted": False,
            "absolute_packet_delivery_probability_admitted": False,
            "station_packet_identity_join_admitted": station_join_admitted,
            "cross_receiver_join_uses_timestamp": False,
            "packet_id_gaps_are_radio_losses": False,
            "development_only": True,
        },
    }
