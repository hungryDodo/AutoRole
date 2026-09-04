"""Explicit hash-bound loader for the held BattLeDIM 2019 evaluation year."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from autorole.data.battledim import (
    BattLeDIMData,
    LeakEvent,
    _parse_semicolon_table,
    _verified_text,
    battledim_root,
    derive_leak_events,
)


PRESSURE_2019_NAME = "2019_SCADA_Pressures.csv"
PRESSURE_2019_SHA256 = "a4af6616059cc9b366bbab76d880b2c772df544970c6ff4d4a29a58704ce05b1"
PRESSURE_2019_SIZE_BYTES = 22_606_417
LEAKAGE_2019_NAME = "2019_Leakages.csv"
LEAKAGE_2019_SHA256 = "b2ffe56b6c2f3b6cdb6aae9aeb30b9c425ba911fff8e3716ae543a56ff7576cd"
LEAKAGE_2019_SIZE_BYTES = 10_414_660
EXPECTED_STEPS = 105_120


@dataclass(frozen=True)
class BattLeDIMHeldYear:
    pressure_sensor_ids: tuple[str, ...]
    timestamps: np.ndarray
    pressure_m: np.ndarray
    leak_ids: tuple[str, ...]
    leak_rates: np.ndarray
    leak_events: tuple[LeakEvent, ...]


def load_battledim_2019(
    reference_2018: BattLeDIMData,
    data_root: str | Path | None = None,
) -> BattLeDIMHeldYear:
    """Open the held year only from an explicitly committed evaluation runner."""

    download = battledim_root(data_root) / "_downloads"
    pressure_ids, pressure_time, pressure = _parse_semicolon_table(
        _verified_text(
            download / PRESSURE_2019_NAME,
            sha256=PRESSURE_2019_SHA256,
            size_bytes=PRESSURE_2019_SIZE_BYTES,
            label="BattLeDIM 2019 pressure evaluation data",
        )
    )
    leak_ids, leakage_time, leak_rates = _parse_semicolon_table(
        _verified_text(
            download / LEAKAGE_2019_NAME,
            sha256=LEAKAGE_2019_SHA256,
            size_bytes=LEAKAGE_2019_SIZE_BYTES,
            label="BattLeDIM 2019 leakage evaluation data",
        )
    )
    reference_ids = tuple(reference_2018.sensors.node_ids)
    link_ids = {link.link_id for link in reference_2018.hydraulic_links}
    if (
        pressure.shape != (EXPECTED_STEPS, len(reference_ids))
        or tuple(pressure_ids) != reference_ids
        or leak_rates.shape[0] != EXPECTED_STEPS
        or leak_rates.shape[1] < 1
        or not np.array_equal(pressure_time, leakage_time)
        or pressure_time[0] != np.datetime64("2019-01-01T00:00:00", "s")
        or pressure_time[-1] != np.datetime64("2019-12-31T23:55:00", "s")
        or not set(leak_ids) <= link_ids
        or not np.all(np.isfinite(pressure))
        or not np.all(np.isfinite(leak_rates))
    ):
        raise ValueError("BattLeDIM 2019 source dimensions, identities, or time roster changed")
    pressure = pressure.astype(np.float64)
    leak_rates = leak_rates.astype(np.float64)
    pressure.setflags(write=False)
    leak_rates.setflags(write=False)
    pressure_time.setflags(write=False)
    return BattLeDIMHeldYear(
        tuple(pressure_ids),
        pressure_time,
        pressure,
        tuple(leak_ids),
        leak_rates,
        derive_leak_events(leak_ids, leak_rates),
    )


__all__ = [
    "BattLeDIMHeldYear",
    "LEAKAGE_2019_SHA256",
    "PRESSURE_2019_SHA256",
    "load_battledim_2019",
]
