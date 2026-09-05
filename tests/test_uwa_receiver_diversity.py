from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from autorole.data.uwa_receiver_diversity import (
    PacketOpportunity,
    build_scheduled_update_proxy,
    filter_recoverable,
    fit_static_receivers,
    paired_comparison,
    select_periodic_policy,
    simulate_policy,
    split_opportunities,
)
from autorole.data.uwa_receiver_diversity_experiment import load_config, run_experiment
from autorole.data.uwa_underground_farm import (
    JointLoad,
    Measurement,
    Receiver2Load,
    ReceiverPacket,
    STATIONS,
)


ROOT = Path(__file__).resolve().parents[1]


def _packet(receiver: int, station: int, packet: int, *, segment: int = 0) -> ReceiverPacket:
    return ReceiverPacket(
        receiver, station, packet, packet * 600,
        (Measurement(1, 1.0, 20.0),), -90.0, -100.0, 10.0, -90.0, segment,
    )


def _joint(count: int = 40) -> JointLoad:
    left = []
    right = []
    for station in STATIONS:
        left.extend(_packet(1, station, packet) for packet in range(1, count + 1) if packet % 5)
        right.extend(_packet(2, station, packet) for packet in range(1, count + 1) if packet % 7)
    metadata = Receiver2Load(tuple(right), len(right), len(right), 0, 0, 0, 0)
    return JointLoad(tuple(left), tuple(right), metadata)


def _rows(length: int = 64) -> dict[int, tuple[PacketOpportunity, ...]]:
    return {
        station: tuple(
            PacketOpportunity(station, 0, ordinal, ordinal % 5 != 0, ordinal % 7 != 0)
            for ordinal in range(length)
        )
        for station in STATIONS
    }


def test_scheduled_proxy_keeps_double_unavailable_integer_ids() -> None:
    source = _joint()
    rows = build_scheduled_update_proxy(source)
    assert all(len(rows[station]) == 40 for station in STATIONS)
    assert rows[1][4].key == (1, 0, 5)
    assert rows[1][4].receiver1_seen is False
    assert rows[1][6].receiver2_seen is False
    phases = split_opportunities(rows)
    assert [len(phases.fit[1]), len(phases.mechanism_select[1]), len(phases.development_audit[1])] == [20, 10, 10]


def test_static_fit_and_failure_switch_use_only_prior_active_outcome() -> None:
    rows = _rows(16)
    static = fit_static_receivers(rows)
    assert static == {station: 2 for station in STATIONS}
    result = simulate_policy(rows, static, policy_id="switch", mode="failure_switch")
    local = [row for row in result.actions if row.key[0] == 1]
    failure = next(index for index, row in enumerate(local) if not row.success)
    assert local[failure].active_receivers == (2,)
    assert local[failure].receiver_before == 2
    assert local[failure].receiver_after == 1
    assert local[failure + 1].active_receivers == (1,)


def test_periodic_probe_changes_responsibility_only_after_dual_action() -> None:
    rows = {station: (
        PacketOpportunity(station, 0, 1, False, True),
        PacketOpportunity(station, 0, 2, True, False),
    ) for station in STATIONS}
    static = {station: 1 for station in STATIONS}
    result = simulate_policy(
        rows, static, policy_id="probe", mode="periodic_probe_adaptive",
        probe_period=4, probe_window=1,
    )
    local = [row for row in result.actions if row.key[0] == 1]
    assert local[0].active_receivers == (1, 2)
    assert local[0].success is True
    assert local[0].receiver_before == 1 and local[0].receiver_after == 2
    assert local[1].active_receivers == (2,)
    assert local[1].success is False


def test_future_and_inactive_outcome_cannot_change_action_prefix() -> None:
    rows = _rows(32)
    static = {station: 1 for station in STATIONS}
    first = simulate_policy(
        rows, static, policy_id="probe", mode="periodic_probe_adaptive",
        probe_period=8, probe_window=2,
    )
    changed = {station: list(values) for station, values in rows.items()}
    target = changed[1][7]
    changed[1][7] = PacketOpportunity(*target.key, target.receiver1_seen, not target.receiver2_seen)
    second = simulate_policy(
        {station: tuple(values) for station, values in changed.items()}, static,
        policy_id="probe", mode="periodic_probe_adaptive", probe_period=8, probe_window=2,
    )
    a = [row for row in first.actions if row.key[0] == 1]
    b = [row for row in second.actions if row.key[0] == 1]
    assert [row.active_receivers for row in a[:8]] == [row.active_receivers for row in b[:8]]
    assert a[7].active_receivers == (1,)


def test_periodic_selection_obeys_extra_receiver_budget() -> None:
    rows = _rows(128)
    static = {station: 1 for station in STATIONS}
    selected, table = select_periodic_policy(
        rows, static, periods=(16, 32), windows=(1, 4),
        maximum_extra_fraction=.065, block_packets=32, admission_eligible=False,
    )
    assert len(table) == 4
    assert selected.metrics["dual_probe_rate"] <= .065
    assert selected.admission_eligible is False


def test_conditional_clock_requires_explicit_filter_and_remains_distinct() -> None:
    rows = _rows(32)
    filtered = filter_recoverable(rows)
    assert sum(map(len, filtered.values())) < sum(map(len, rows.values()))
    static = {station: 1 for station in STATIONS}
    full = simulate_policy(rows, static, policy_id="full", mode="static", admission_eligible=False)
    hidden = simulate_policy(filtered, static, policy_id="hidden", mode="static", admission_eligible=False)
    assert full.action_sha256 != hidden.action_sha256
    assert hidden.admission_eligible is False


def test_paired_comparison_rejects_different_populations() -> None:
    rows = _rows(16)
    static = {station: 1 for station in STATIONS}
    full = simulate_policy(rows, static, policy_id="full", mode="static")
    hidden = simulate_policy(filter_recoverable(rows), static, policy_id="hidden", mode="static")
    try:
        paired_comparison(full, hidden)
    except ValueError as error:
        assert "identical packet population" in str(error)
    else:
        raise AssertionError("different populations compared")


def test_config_and_runner_dry_path_are_frozen_and_source_free(tmp_path: Path) -> None:
    config = load_config(ROOT / "configs/tasks/uwa_receiver_diversity_root_cause.yaml")
    assert config["mechanism"]["maximum_extra_active_receiver_fraction"] == .065
    absent = tmp_path / "absent"
    process = subprocess.run(
        [sys.executable, "scripts/data/run_uwa_receiver_diversity_root_cause.py", "--data-root", str(absent)],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    result = json.loads(process.stdout)
    assert result["ready"] is True
    assert result["opens_source"] is False
    assert result["writes_output"] is False
    assert not absent.exists()


def test_experiment_keeps_hidden_union_clock_diagnostic_ineligible() -> None:
    config = load_config(ROOT / "configs/tasks/uwa_receiver_diversity_root_cause.yaml")
    result = run_experiment(_joint(320), config)
    assert result["hidden_union_clock_diagnostic"]["admission_eligible"] is False
    assert result["boundaries"]["full_transmitter_attempt_denominator_known"] is False
    assert result["population"]["policy_clock"] == "all scheduled-update proxy opportunities"
    assert result["receiver_rates_by_phase_and_station"]["fit"]["1"]["opportunities"] == 160
