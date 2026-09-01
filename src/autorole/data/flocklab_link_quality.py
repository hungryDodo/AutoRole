"""Descriptive adapter for consumed FlockLab pairwise link measurements."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import io
from pathlib import Path
from typing import Any
import zipfile

import numpy as np

from autorole.data.paths import dataset_dir
from autorole.data.source_file import verified_regular_file


MONTHS = ("2019-07", "2019-08", "2019-09")
ARCHIVES = {
    "2019-07": (
        "2019-07_preprocessed_all.zip",
        "bb1f4d2f7a58c70b2a83c43d10ff24e100bcead0fd1684c650dffc83573b7298",
        13_660_728,
    ),
    "2019-08": (
        "2019-08_preprocessed_all.zip",
        "4b718212b4c8bb4116292dd196ab10ac06e05b9f85667e80afd725fd2aed6b25",
        16_617_554,
    ),
    "2019-09": (
        "2019-09_preprocessed_all.zip",
        "d2fdb72bf515b1e3aa3b74c63e6fff403506ee80b08a5267aa2a8e7e30c58bee",
        19_486_095,
    ),
}
HEADER = (
    "date_time",
    "test_number",
    "rf_channel",
    "tx_power",
    "payload",
    "host_id",
    "random_seed",
    "snd_id",
    "rcv_id",
    "rcv_total",
    "rcv_stream",
)


@dataclass(frozen=True)
class FlockLabLinkProfile:
    timestamp: np.ndarray
    month: np.ndarray
    platform: np.ndarray
    test_number: np.ndarray
    rf_channel: np.ndarray
    tx_power_dbm: np.ndarray
    payload_bytes: np.ndarray
    sender_id: np.ndarray
    receiver_id: np.ndarray
    received: np.ndarray
    trials: np.ndarray
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        arrays = (
            self.timestamp,
            self.month,
            self.platform,
            self.test_number,
            self.rf_channel,
            self.tx_power_dbm,
            self.payload_bytes,
            self.sender_id,
            self.receiver_id,
            self.received,
            self.trials,
        )
        lengths = {len(value) for value in arrays}
        if lengths != {len(self.timestamp)} or len(self.timestamp) == 0:
            raise ValueError("FlockLab link arrays must be non-empty and aligned")
        if (
            np.any(self.trials != 100)
            or np.any(self.received < 0)
            or np.any(self.received > self.trials)
            or np.any(self.sender_id == self.receiver_id)
        ):
            raise ValueError("FlockLab packet counts or endpoints are invalid")

    @property
    def prr(self) -> np.ndarray:
        return self.received.astype(np.float64) / self.trials.astype(np.float64)


def flocklab_root(data_root: str | Path | None = None) -> Path:
    return dataset_dir(data_root, "flocklab_link_quality")


def _data_members(archive: zipfile.ZipFile, month: str) -> list[str]:
    names = archive.namelist()
    if len(names) != len(set(names)):
        raise ValueError(f"FlockLab {month} archive contains duplicate members")
    expected = sorted(name for name in names if name.endswith(".csv"))
    suffixes = {Path(name).stem.removeprefix(f"{month}_FlockLab_") for name in expected}
    if len(expected) != 2 or suffixes != {"dpp-cc430", "sky"}:
        raise ValueError(f"FlockLab {month} member roster is unsupported")
    return expected


def load_flocklab_link_profile(
    data_root: str | Path | None = None,
    *,
    months: tuple[str, ...] = MONTHS,
    max_rows_per_member: int | None = None,
    row_stride: int = 1,
) -> FlockLabLinkProfile:
    """Load already-consumed months for descriptive G_radio profiling only."""

    if not months or len(set(months)) != len(months) or any(month not in MONTHS for month in months):
        raise ValueError("FlockLab months must be a unique subset of July--September 2019")
    if max_rows_per_member is not None and max_rows_per_member <= 0:
        raise ValueError("max_rows_per_member must be positive")
    if isinstance(row_stride, bool) or not isinstance(row_stride, int) or row_stride <= 0:
        raise ValueError("row_stride must be a positive integer")
    columns: dict[str, list[Any]] = {
        key: []
        for key in (
            "timestamp",
            "month",
            "platform",
            "test_number",
            "rf_channel",
            "tx_power_dbm",
            "payload_bytes",
            "sender_id",
            "receiver_id",
            "received",
            "trials",
        )
    }
    opened_members: list[str] = []
    missing_pair_rows = 0
    stream_total_disagreements = 0
    excess_receptions_over_unique_sequence_ids = 0
    stream_missing_with_total_rows = 0
    root = flocklab_root(data_root) / "_downloads"
    for month in months:
        archive_name, digest, size = ARCHIVES[month]
        with verified_regular_file(
            root / archive_name,
            expected_sha256=digest,
            expected_size_bytes=size,
            label=f"FlockLab {month} archive",
        ) as (source, _):
            with zipfile.ZipFile(source) as archive:
                for name in _data_members(archive, month):
                    platform = Path(name).stem.removeprefix(f"{month}_FlockLab_")
                    opened_members.append(name)
                    with archive.open(name) as raw_member:
                        text = io.TextIOWrapper(raw_member, encoding="utf-8", newline="")
                        reader = csv.DictReader(text)
                        if tuple(reader.fieldnames or ()) != HEADER:
                            raise ValueError("FlockLab CSV header is unsupported")
                        kept_rows = 0
                        for row_index, row in enumerate(reader):
                            if row_index % row_stride:
                                continue
                            if max_rows_per_member is not None and kept_rows >= max_rows_per_member:
                                break
                            kept_rows += 1
                            total_field = row["rcv_total"]
                            stream_field = row["rcv_stream"]
                            if total_field in {None, ""} and stream_field in {None, ""}:
                                missing_pair_rows += 1
                                continue
                            if total_field in {None, ""}:
                                raise ValueError("FlockLab reception total is missing while stream exists")
                            received = int(total_field)
                            if not 0 <= received <= 100:
                                raise ValueError("FlockLab reception stream is inconsistent")
                            if stream_field in {None, ""}:
                                stream_missing_with_total_rows += 1
                            else:
                                stream = stream_field
                                unique_received = stream.count("1")
                                if (
                                    len(stream) != 100
                                    or set(stream) - {"0", "1"}
                                    or unique_received > received
                                ):
                                    raise ValueError("FlockLab reception stream is inconsistent")
                                stream_total_disagreements += int(unique_received != received)
                                excess_receptions_over_unique_sequence_ids += received - unique_received
                            sender, receiver = int(row["snd_id"]), int(row["rcv_id"])
                            columns["timestamp"].append(row["date_time"])
                            columns["month"].append(month)
                            columns["platform"].append(platform)
                            columns["test_number"].append(int(row["test_number"]))
                            columns["rf_channel"].append(int(row["rf_channel"]))
                            columns["tx_power_dbm"].append(int(row["tx_power"]))
                            columns["payload_bytes"].append(int(row["payload"]))
                            columns["sender_id"].append(sender)
                            columns["receiver_id"].append(receiver)
                            columns["received"].append(received)
                            columns["trials"].append(100)
    string_fields = {"timestamp", "month", "platform"}
    arrays = {
        key: np.asarray(value, dtype=str if key in string_fields else np.int64)
        for key, value in columns.items()
    }
    return FlockLabLinkProfile(
        **arrays,
        metadata={
            "dataset": "flocklab_link_quality",
            "evidence_scope": "descriptive_consumed_month_profile_only",
            "source": {
                "archive_sha256": {month: ARCHIVES[month][1] for month in months},
                "rights": "CC BY 4.0",
            },
            "opened_months": list(months),
            "opened_members": opened_members,
            "later_months_opened": False,
            "g_radio_provenance": "empirical_directed_100_strobe_pairwise_tests",
            "g_sense": None,
            "g_interact": None,
            "trial_count_per_row": 100,
            "missing_pair_rows_skipped_without_imputation": missing_pair_rows,
            "stream_total_disagreement_rows": stream_total_disagreements,
            "stream_missing_with_total_rows": stream_missing_with_total_rows,
            "excess_receptions_over_unique_sequence_ids": (
                excess_receptions_over_unique_sequence_ids
            ),
            "platform_boundary": "FlockLab_sky_and_dpp_cc430_not_nrf52840_ble",
            "fresh_claim_allowed": False,
            "row_limit_per_member": max_rows_per_member,
            "row_stride": row_stride,
        },
    )


__all__ = [
    "ARCHIVES",
    "FlockLabLinkProfile",
    "MONTHS",
    "flocklab_root",
    "load_flocklab_link_profile",
]
