from __future__ import annotations

from autorole.sim.causal_mesh import CausalMeshSimulator
from autorole.sim.event_network import (
    BurstLossConfig,
    DetailedEventNetworkBackend,
    NetworkScenario,
    RadioProfile,
    TxRequest,
)
from autorole.sim.keyed_link_outcomes import (
    KeyedLinkOutcomes,
    KeyedPacketIdentity,
)


def _radio() -> RadioProfile:
    return RadioProfile(
        bitrate_bps=1_000_000,
        frame_overhead_bytes=0,
        ack_bytes=1,
        propagation_delay_us=0,
        ack_turnaround_us=0,
        interframe_gap_us=0,
        retry_backoff_us=1,
        max_retries=2,
    )


def _loss() -> BurstLossConfig:
    return BurstLossConfig(
        good_drop_probability=0.5,
        bad_drop_probability=0.5,
        good_to_bad_probability=0.0,
        bad_to_good_probability=0.0,
    )


def _backend_common_signature(insert_unrelated: bool):
    trace: list[dict[str, object]] = []
    scenario = NetworkScenario(
        node_count=3,
        directed_links=((0, 1), (1, 0), (2, 1), (1, 2)),
        seed=16,
        run_id="keyed-fixture",
    )
    backend = DetailedEventNetworkBackend(
        scenario,
        _radio(),
        _loss(),
        trace_sink=trace.append,
        keyed_outcomes=KeyedLinkOutcomes(scenario.seed),
    )
    if insert_unrelated:
        request = TxRequest("unrelated", 0, 2, 1, b"u", ack=True)
        key = KeyedPacketIdentity(6, 2, 2, 1, 0, 2, 1)
        backend.submit(request, outcome_keys={request.packet_id: key})
        backend.run_until_idle()

    request = TxRequest("common", 0, 0, 1, b"c", ack=True)
    # The semantic key is identical across arms.  It is not a local send ordinal.
    key = KeyedPacketIdentity(7, 0, 0, 1, 0, 0, 1)
    backend.submit(request, outcome_keys={request.packet_id: key})
    [outcome] = backend.run_until_idle()
    frame_events = {
        "tx_start",
        "loss_sample",
        "data_received",
        "rx_duplicate",
        "ack_start",
        "ack_drop",
        "ack_received",
        "retry_scheduled",
        "packet_complete",
    }
    signature = [
        (
            row["event"],
            row.get("attempt"),
            row.get("frame_type"),
            row.get("lost"),
            row.get("drop_reason"),
        )
        for row in trace
        if row.get("packet_id") == "common" and row["event"] in frame_events
    ]
    summary = (
        outcome.status,
        outcome.attempts,
        outcome.retries,
        outcome.payload,
        outcome.drop_reason,
    )
    return summary, signature


def test_unrelated_packet_cannot_shift_common_data_ack_retry_outcomes() -> None:
    plain = _backend_common_signature(False)
    inserted = _backend_common_signature(True)

    assert plain == inserted
    assert plain[0][:3] == ("delivered", 3, 2)
    events = [row[0] for row in plain[1]]
    assert events.count("ack_drop") == 2
    assert events.count("retry_scheduled") == 2
    assert events.count("ack_received") == 1


def test_key_and_transport_seed_are_part_of_the_draw() -> None:
    identity = KeyedPacketIdentity(7, 0, 0, 1, 0, 0, 1)
    changed_identity = KeyedPacketIdentity(7, 1, 0, 1, 0, 0, 1)

    base = KeyedLinkOutcomes(16).sample(
        identity, retry_attempt=1, frame_type="ack", burst_loss=_loss()
    )
    different_key = KeyedLinkOutcomes(16).sample(
        changed_identity, retry_attempt=1, frame_type="ack", burst_loss=_loss()
    )
    different_seed = KeyedLinkOutcomes(17).sample(
        identity, retry_attempt=1, frame_type="data", burst_loss=_loss()
    )
    base_data = KeyedLinkOutcomes(16).sample(
        identity, retry_attempt=1, frame_type="data", burst_loss=_loss()
    )

    assert base.lost is True
    assert different_key.lost is False
    assert base_data.lost is False
    assert different_seed.lost is True


def _mesh_common_signature(insert_unrelated: bool) -> tuple[object, ...]:
    simulator = CausalMeshSimulator(
        node_count=4,
        topology="mesh",
        seed=3,
        transport_seed=16,
        radio=_radio(),
        burst_loss=_loss(),
        keyed_transport=True,
    )
    if insert_unrelated:
        simulator.route_payload(
            3,
            2,
            payload_bytes=1,
            horizon=1,
            logical_step=6,
            logical_packet=2,
        )
    route = simulator.route_payload(
        0,
        1,
        payload_bytes=1,
        horizon=1,
        logical_step=7,
        logical_packet=0,
    )
    return (
        route.status,
        route.planned_hops,
        route.executed_hops,
        route.successful_hops,
        route.attempts,
        route.retries,
        route.tx_byte_hops,
        route.rx_byte_hops,
    )


def test_causal_mesh_forwards_stable_semantic_keys() -> None:
    assert _mesh_common_signature(False) == _mesh_common_signature(True)
