from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from autorole.sim.event_network import (
    BurstLossConfig,
    DetailedEventNetworkBackend,
    NetworkScenario,
    RadioProfile,
    TxRequest,
)
from autorole.sim.network_trace import (
    CANONICAL_TRACE_SCHEMA,
    CANONICAL_TRACE_VERSION,
    trace_sha256,
)


ROOT = Path(__file__).resolve().parents[1]


def _scenario(*links: tuple[int, int], seed: int = 23) -> NetworkScenario:
    return NetworkScenario(
        node_count=max(max(link) for link in links) + 1,
        directed_links=links,
        seed=seed,
        run_id="event-test",
    )


def test_airtime_serializes_one_radio_and_trace_is_canonical():
    trace: list[dict] = []
    backend = DetailedEventNetworkBackend(
        _scenario((0, 1), (0, 2)),
        RadioProfile(
            bitrate_bps=1_000_000,
            frame_overhead_bytes=0,
            propagation_delay_us=5,
            interframe_gap_us=10,
            max_retries=0,
        ),
        trace_sink=trace.append,
    )
    backend.submit(
        [
            TxRequest("first", 0, 0, 1, b"0123456789", ack=False),
            TxRequest("second", 0, 0, 2, b"abcdefghij", ack=False),
        ]
    )

    outcomes = backend.run_until_idle()

    assert [(event.packet_id, event.received_at_us) for event in outcomes] == [
        ("first", 85),
        ("second", 175),
    ]
    assert [event.airtime_us for event in outcomes] == [80, 80]
    starts = [event["time_us"] for event in trace if event["event"] == "tx_start"]
    assert starts == [0, 90]
    assert all(event["schema"] == CANONICAL_TRACE_SCHEMA for event in trace)
    assert all(event["schema_version"] == CANONICAL_TRACE_VERSION for event in trace)
    assert [event["event_id"] for event in trace] == list(range(len(trace)))
    assert {event["scenario_hash"] for event in trace} == {backend.scenario_hash}


def test_relay_fanin_and_backlogged_forward_share_one_phy_at_original_deadline():
    """Reuse endpoint scheduling, not a new MAC or a PHY-collision experiment."""
    trace: list[dict] = []
    backend = DetailedEventNetworkBackend(
        _scenario((0, 1), (1, 0), (2, 1), (1, 2), (1, 3), (3, 1)),
        RadioProfile(bitrate_bps=250_000, frame_overhead_bytes=9, ack_bytes=5,
            propagation_delay_us=1, ack_turnaround_us=192, retry_backoff_us=320,
            max_retries=2),
        trace_sink=trace.append,
    )
    # Forwarding payload was already buffered before this burst, not a future RX.
    backend.submit([TxRequest('left', 0, 0, 1, b'L', ack=True, deadline_us=300_000),
                    TxRequest('right', 0, 2, 1, b'R', ack=True, deadline_us=300_000),
                    TxRequest('backlog', 0, 1, 3, b'B', ack=True, deadline_us=300_000)])
    outcomes = backend.run_until_idle()
    assert len(outcomes) == 3 and all(o.status == 'delivered' and o.attempts == 1 for o in outcomes)
    intervals = []
    for event in trace:
        if event['event'] not in ('tx_start', 'ack_start'): continue
        sender = event['src'] if event['event'] == 'tx_start' else event['dst']
        # ACK reception completes at another endpoint after this relay has stopped TX.
        # Check this PHY's airtime, not the entire transaction's remote completion.
        start = event['time_us'] + (0 if sender == 1 else 1)
        intervals.append((start, start + event['airtime_us']))
    intervals.sort()
    assert len(intervals) == 6  # DATA plus ACK, incoming or outgoing at relay 1.
    assert all(end <= following for (_, end), (following, _) in zip(intervals, intervals[1:]))
    assert intervals[-1][1] < 300_000  # This tiny workload does NOT demonstrate scarcity.


def test_freiburg_no_loss_serial_service_envelope_fits_original_deadline():
    """Conditional capacity bound, not native task/energy or burst-loss evidence."""
    import yaml

    def budget_k(parent: dict, budget_id: str, nodes: int) -> int:
        row = next(item for item in parent["budgets"] if item["id"] == budget_id)
        count = int(row["value"]) if row["kind"] == "fixed_k" else int(round(nodes * row["value"]))
        assert 1 <= count < nodes
        return count

    design = yaml.safe_load((ROOT / 'configs/tasks/spatial_event_finite_hop_pilot.yaml').read_bytes())
    parent = yaml.safe_load((ROOT / design['parent_task']['path']).read_bytes())
    transport = design['transport']
    assert transport['profiles']['no_loss']['good_drop_probability'] == 0.0
    assert transport['profiles']['no_loss']['bad_drop_probability'] == 0.0
    radio = RadioProfile(bitrate_bps=transport['bitrate_bps'],
            frame_overhead_bytes=transport['data_frame_overhead_bytes'], ack_bytes=transport['ack_bytes'],
            propagation_delay_us=transport['propagation_delay_us'], ack_turnaround_us=transport['ack_turnaround_us'])
    depth, slot, deadline = design['graph_layers']['maximum_tree_hops'], transport['scheduled_receive_window_us'], transport['deadline_us']
    assert (depth, slot, deadline) == (3, 2_000, 300_000)
    envelopes = {}
    for nodes in (21, 41):
        for budget in design['pilot_matrix']['budgets']:
            k = budget_k(parent, budget, nodes)
            maximum_payload = max(design['score_codec']['moment_summary_bytes'], 1 + 2 * k)
            full_exchange = (radio.data_airtime_us(maximum_payload) + radio.ack_airtime_us()
                             + radio.ack_turnaround_us + 2 * radio.propagation_delay_us)
            assert full_exchange <= slot
            # Global serialization avoids interference. All possible receives are reserved;
            # no actual send times, free intent, compression benefit or sleep gain is assumed.
            assignments = depth * k
            individual = slot * (depth * (nodes - 1) + assignments)
            aggregated = slot * ((nodes - 1) + assignments)
            assert individual <= deadline and aggregated <= deadline
            envelopes[nodes, budget] = individual, aggregated
    assert envelopes[41, 'fixed_fraction_20pct'] == (288_000, 128_000)
    assert envelopes[41, 'fixed_k_4'] == (264_000, 104_000)
    assert envelopes[21, 'fixed_k_4'] == (144_000, 64_000)


def test_ack_transaction_has_priority_over_queued_data():
    trace: list[dict] = []
    backend = DetailedEventNetworkBackend(
        _scenario((0, 1), (1, 0)),
        RadioProfile(
            bitrate_bps=1_000_000,
            frame_overhead_bytes=0,
            ack_bytes=1,
            propagation_delay_us=0,
            ack_turnaround_us=2,
            interframe_gap_us=0,
            max_retries=0,
        ),
        trace_sink=trace.append,
    )
    backend.submit(
        [
            TxRequest("first", 0, 0, 1, b"a", ack=True),
            TxRequest("second", 0, 0, 1, b"b", ack=True),
        ]
    )

    outcomes = backend.run_until_idle()

    assert [(event.packet_id, event.time_us) for event in outcomes] == [
        ("first", 18),
        ("second", 36),
    ]
    tx_starts = [event["time_us"] for event in trace if event["event"] == "tx_start"]
    ack_starts = [event["time_us"] for event in trace if event["event"] == "ack_start"]
    assert tx_starts == [0, 18]
    assert ack_starts == [10, 28]


def test_burst_loss_ack_retry_and_duplicate_suppression():
    trace: list[dict] = []
    backend = DetailedEventNetworkBackend(
        _scenario((0, 1), (1, 0)),
        RadioProfile(
            bitrate_bps=1_000_000,
            frame_overhead_bytes=0,
            ack_bytes=1,
            propagation_delay_us=0,
            ack_turnaround_us=0,
            interframe_gap_us=0,
            retry_backoff_us=10,
            max_retries=2,
        ),
        BurstLossConfig(
            good_drop_probability=0.0,
            bad_drop_probability=1.0,
            good_to_bad_probability=0.0,
            bad_to_good_probability=1.0,
            initial_bad=True,
        ),
        trace_sink=trace.append,
    )
    backend.submit(TxRequest("retry", 0, 0, 1, b"x", ack=True))

    [outcome] = backend.run_until_idle()

    assert outcome.status == "delivered"
    assert outcome.attempts == 3
    assert outcome.retries == 2
    assert outcome.received_at_us == 26
    assert outcome.time_us == 60
    assert outcome.latency_us == 26
    assert outcome.airtime_us == 40
    assert outcome.payload == b"x"
    events = [event["event"] for event in trace]
    assert events.count("retry_scheduled") == 2
    assert events.count("data_drop") == 1
    assert events.count("ack_drop") == 1
    assert events.count("rx_duplicate") == 1
    assert events.count("ack_received") == 1


def test_disconnect_recovery_allows_a_later_retry():
    trace: list[dict] = []
    backend = DetailedEventNetworkBackend(
        _scenario((0, 1)),
        RadioProfile(
            bitrate_bps=1_000_000,
            frame_overhead_bytes=0,
            propagation_delay_us=0,
            retry_backoff_us=20,
            max_retries=4,
        ),
        trace_sink=trace.append,
    )
    backend.disconnect(1, at_us=0)
    backend.recover(1, at_us=50)
    backend.submit(TxRequest("recover", 0, 0, 1, b"x", ack=False))

    [outcome] = backend.run_until_idle()

    assert outcome.status == "delivered"
    assert outcome.received_at_us == 64
    assert outcome.attempts == 3
    assert [event["event"] for event in trace].count("data_drop") == 2
    assert [(event["event"], event["time_us"]) for event in trace if event["event"] in {"disconnect", "recover"}] == [
        ("disconnect", 0),
        ("recover", 50),
    ]


def test_deadline_expires_before_oversized_frame_can_start():
    trace: list[dict] = []
    backend = DetailedEventNetworkBackend(
        _scenario((0, 1)),
        RadioProfile(
            bitrate_bps=1_000_000,
            frame_overhead_bytes=0,
            propagation_delay_us=0,
            max_retries=0,
        ),
        trace_sink=trace.append,
    )
    backend.submit(TxRequest("late", 0, 0, 1, bytes(100), ack=False, deadline_us=500))

    assert backend.advance(499) == []
    [outcome] = backend.advance(500)

    assert outcome.status == "deadline_expired"
    assert outcome.drop_reason == "deadline"
    assert outcome.received_at_us is None
    assert outcome.time_us == 500
    assert outcome.attempts == 0
    assert any(event["event"] == "deadline_blocked" for event in trace)


def test_queued_frame_expires_at_deadline_instead_of_future_radio_slot():
    backend = DetailedEventNetworkBackend(
        _scenario((0, 1)),
        RadioProfile(
            bitrate_bps=1_000_000,
            frame_overhead_bytes=0,
            propagation_delay_us=0,
            max_retries=0,
        ),
    )
    backend.submit(
        [
            TxRequest("fits", 0, 0, 1, bytes(200), ack=False, deadline_us=3_000),
            TxRequest("queued", 0, 0, 1, bytes(100), ack=False, deadline_us=1_000),
        ]
    )

    outcomes = backend.run_until_idle()

    assert [(event.packet_id, event.status, event.time_us) for event in outcomes] == [
        ("queued", "deadline_expired", 1_000),
        ("fits", "delivered", 1_600),
    ]
    assert outcomes[0].attempts == 0


def test_missing_reverse_link_reports_delivered_without_ack_confirmation():
    backend = DetailedEventNetworkBackend(
        _scenario((0, 1)),
        RadioProfile(
            bitrate_bps=1_000_000,
            frame_overhead_bytes=0,
            ack_bytes=1,
            propagation_delay_us=0,
            ack_turnaround_us=0,
            max_retries=0,
        ),
    )
    backend.submit(TxRequest("one-way", 0, 0, 1, b"x", ack=True))

    [outcome] = backend.run_until_idle()

    assert outcome.status == "delivered_unconfirmed"
    assert outcome.received_at_us == 8
    assert outcome.drop_reason == "ack_no_reverse_link"


def test_seed_reproduces_burst_trace_and_outcomes():
    def run_once():
        trace: list[dict] = []
        backend = DetailedEventNetworkBackend(
            _scenario((0, 1), seed=41),
            RadioProfile(
                bitrate_bps=250_000,
                frame_overhead_bytes=3,
                ack_bytes=2,
                propagation_delay_us=7,
                retry_backoff_us=13,
                max_retries=2,
            ),
            BurstLossConfig(
                good_drop_probability=0.2,
                bad_drop_probability=0.8,
                good_to_bad_probability=0.6,
                bad_to_good_probability=0.4,
            ),
            trace_sink=trace.append,
        )
        backend.submit(
            [TxRequest(f"packet-{index}", index * 100, 0, 1, bytes([index]), ack=True) for index in range(6)]
        )
        return backend.run_until_idle(), trace

    first_outcomes, first_trace = run_once()
    second_outcomes, second_trace = run_once()

    assert first_outcomes == second_outcomes
    assert first_trace == second_trace


def test_event_backend_cli_has_dry_run_and_jsonl_smoke(tmp_path):
    script = str(ROOT / "scripts/sim/run_event_network.py")
    dry_run = subprocess.run(
        [sys.executable, script, "--nodes", "5", "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
    )
    plan = json.loads(dry_run.stdout)
    assert plan["dry_run"] is True
    assert plan["nodes"] == 5
    assert plan["topology"] == "ring"

    trace_path = tmp_path / "event-trace.jsonl"
    smoke = subprocess.run(
        [
            sys.executable,
            script,
            "--nodes",
            "5",
            "--rounds",
            "3",
            "--seed",
            "23",
            "--trace-jsonl",
            str(trace_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads(smoke.stdout)
    records = [json.loads(line) for line in trace_path.read_text().splitlines()]

    assert summary["dry_run"] is False
    assert summary["requests"] == sum(summary["status_counts"].values())
    assert summary["event_counts"]["disconnect"] == 1
    assert summary["event_counts"]["recover"] == 1
    assert summary["trace_records"] == len(records)
    assert len(summary["trace_sha256"]) == 64
    assert summary["trace_sha256"] == trace_sha256(records)
    assert all(record["schema_version"] == CANONICAL_TRACE_VERSION for record in records)
