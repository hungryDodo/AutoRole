from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

from autorole.data.flocklab_sky_trace import FlockLabSkyTrace

NODE_IDS = (1, 2, 3, 4, 6, 8, 10, 11, 13, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 28, 32, 33)
POOLS = {
    1: (3, 15, 2), 2: (3, 15, 32), 4: (3, 15, 32),
    6: (3, 23, 15), 8: (3, 15, 32), 13: (25, 11, 26),
    15: (32, 3, 1), 16: (3, 23, 20), 17: (25, 23, 11),
    19: (26, 25, 23), 20: (26, 25, 23), 22: (3, 23, 20),
    24: (23, 26, 20), 27: (23, 3, 20), 28: (3, 23, 25),
    33: (3, 32, 15),
}


def _trace(steps: int, month: str, phase: int = 0) -> FlockLabSkyTrace:
    count = len(NODE_IDS)
    prr = np.full((steps, count, count), 0.15, dtype=np.float64)
    prr[:, np.arange(count), np.arange(count)] = 1.0
    index = {node_id: offset for offset, node_id in enumerate(NODE_IDS)}
    sink = index[10]
    relays = sorted({relay for pool in POOLS.values() for relay in pool})
    for relay in relays:
        prr[:, index[relay], sink] = 0.5
    for source, pool in POOLS.items():
        for relay in pool:
            prr[:, index[source], index[relay]] = 1.0
    if month != "2019-07":
        for relay in relays:
            prr[:, index[relay], sink] = 0.2
        for step in range(steps):
            lead = (step // 12 + phase) % len(relays)
            prr[step, index[relays[lead]], sink] = 0.9
            prr[step, index[relays[(lead + 1) % len(relays)]], sink] = 0.7
    return FlockLabSkyTrace(
        timestamps=tuple(
            datetime(2019, int(month[-2:]), 1, tzinfo=timezone.utc)
            + timedelta(hours=2 * step) for step in range(steps)
        ),
        test_ids=tuple(range(steps)),
        node_ids=NODE_IDS,
        prr=prr,
        audit={"synthetic_fixture": True, "month": month},
    )
