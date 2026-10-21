from __future__ import annotations

import numpy as np

from autorole.data.room_climate import LOCATION_NODES, RoomClimateMeasurement


def _measurement(location: str, measurement_id: int, rows: int = 64) -> RoomClimateMeasurement:
    nodes = np.asarray(LOCATION_NODES[location], dtype=np.int64)
    node_id = np.resize(nodes, rows)
    phase = (np.arange(rows) + 3 * measurement_id) % 48
    occupancy = ((phase >= 10) & (phase < 34)).astype(np.int64)
    offset = node_id.astype(np.float64) * 0.07
    temperature = 20.0 + offset + 0.8 * occupancy + 0.05 * np.sin(np.arange(rows) / 4)
    humidity = 42.0 - offset + 1.5 * occupancy + 0.07 * np.cos(np.arange(rows) / 5)
    if location == "B":
        temperature += 0.3
        humidity -= 0.4
    return RoomClimateMeasurement(
        location=location,
        measurement_id=measurement_id,
        source_path=f"synthetic/{location}_{measurement_id:02d}.csv",
        source_sha256="0" * 64,
        source_git_blob_sha1="0" * 40,
        source_row_count=rows,
        exact_duplicate_rows_collapsed=0,
        event_id=np.arange(1, rows + 1, dtype=np.int64),
        absolute_time_ms=np.arange(rows, dtype=np.int64) * 1000 + measurement_id * 1_000_000,
        relative_time_s=np.arange(rows, dtype=np.int64),
        node_id=node_id,
        climate=np.column_stack((temperature, humidity)),
        occupancy_count=occupancy,
        activity=occupancy,
        door_open=np.zeros(rows, dtype=np.int64),
        window_open=np.zeros(rows, dtype=np.int64),
    )
