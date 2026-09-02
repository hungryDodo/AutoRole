from __future__ import annotations

import numpy as np
import pytest

from autorole.data.battledim import (
    derive_leak_events,
    parse_epanet_network,
    sensor_knn_graph,
)


NETWORK = """
[JUNCTIONS]
n1 0 0
n2 0 0
n3 0 0
n4 0 0
[PIPES]
p1 n1 n2 1 1 1 0 Open
p2 n2 n3 1 1 1 0 Open
[VALVES]
v1 n3 n4 1 PRV 1 0
[COORDINATES]
n1 0 0
n2 1 0
n3 2 0
n4 3 0
"""


def test_epanet_parser_keeps_hydraulic_semantics_separate() -> None:
    nodes, links, coordinates = parse_epanet_network(NETWORK)

    assert nodes == ("n1", "n2", "n3", "n4")
    assert [(link.link_id, link.kind) for link in links] == [
        ("p1", "pipe"),
        ("p2", "pipe"),
        ("v1", "valve"),
    ]
    assert coordinates["n4"] == (3.0, 0.0)


def test_leak_events_derive_abrupt_and_incipient_without_future_metadata() -> None:
    rates = np.asarray(
        [
            [0.0, 0.0],
            [0.8, 0.01],
            [0.9, 0.04],
            [0.0, 0.10],
            [0.0, 0.0],
        ],
        dtype=np.float32,
    )

    abrupt, incipient = derive_leak_events(("p1", "p2"), rates)

    assert (abrupt.start_step, abrupt.ten_percent_step, abrupt.onset) == (1, 1, "abrupt")
    assert (incipient.start_step, incipient.ten_percent_step, incipient.onset) == (
        1,
        2,
        "incipient",
    )
    assert incipient.end_step_exclusive == 4


def test_leak_event_derivation_rejects_discontinuous_intervals() -> None:
    with pytest.raises(ValueError, match="discontinuous"):
        derive_leak_events(("p1",), np.asarray([[0.1], [0.0], [0.2]]))


def test_sensor_knn_graph_is_symmetric_and_uses_hydraulic_hops() -> None:
    hops = np.asarray(
        [
            [0, 1, 2, 3],
            [1, 0, 1, 2],
            [2, 1, 0, 1],
            [3, 2, 1, 0],
        ],
        dtype=np.int32,
    )

    edge_index, edge_weight = sensor_knn_graph(hops, neighbors=1)
    edges = {tuple(pair) for pair in edge_index.T.tolist()}

    assert edges == {(0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2)}
    assert np.all(edge_weight == 1.0)
