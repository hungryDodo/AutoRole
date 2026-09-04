from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from autorole.data.flocklab_packet_trace import load_flocklab_packet_trace
from autorole.data.flocklab_sky_trace import (
    JULY_OCTOBER_COMMON_NODE_IDS,
    NOVEMBER_SPEC,
    load_flocklab_sky_trace,
)


DATA_ROOT = Path.home() / "projects/datasets"


def test_native_november_packet_streams_bind_the_aggregate_trace() -> None:
    archive = DATA_ROOT / "flocklab_link_quality" / "_downloads" / NOVEMBER_SPEC.archive_name
    if not archive.is_file():
        pytest.skip("local November FlockLab archive is unavailable")
    aggregate = load_flocklab_sky_trace(
        DATA_ROOT, NOVEMBER_SPEC, JULY_OCTOBER_COMMON_NODE_IDS,
        expected_retained_tests=108,
    )
    packets = load_flocklab_packet_trace(DATA_ROOT, NOVEMBER_SPEC, aggregate)
    assert packets.streams.shape == (108, 24, 24, 100)
    assert packets.streams.dtype == np.uint8
    assert not packets.streams.flags.writeable
    mask = ~np.eye(24, dtype=bool)
    assert np.array_equal(packets.streams.mean(axis=-1)[:, mask], aggregate.prr[:, mask])
    assert packets.audit["stream_total_disagreement_rows"] == 0
    assert packets.audit["aggregate_trace_bound"] is True
