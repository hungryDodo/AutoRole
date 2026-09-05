"""Causal receiver-diversity replay on the UWA scheduled-update proxy."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json
from typing import Iterable, Mapping

import numpy as np

from autorole.data.uwa_underground_farm import JointLoad, ReceiverPacket, STATIONS


POLICY_MODES = (
    "static",
    "always_receiver_1",
    "always_receiver_2",
    "failure_switch",
    "periodic_probe_masked",
    "periodic_probe_adaptive",
    "both_receivers",
)


@dataclass(frozen=True)
class PacketOpportunity:
    station: int
    segment: int
    packet_id: int
    receiver1_seen: bool
    receiver2_seen: bool

    @property
    def key(self) -> tuple[int, int, int]:
        return (self.station, self.segment, self.packet_id)

    @property
    def recoverable(self) -> bool:
        return self.receiver1_seen or self.receiver2_seen


@dataclass(frozen=True)
class OpportunityPhases:
    fit: Mapping[int, tuple[PacketOpportunity, ...]]
    mechanism_select: Mapping[int, tuple[PacketOpportunity, ...]]
    development_audit: Mapping[int, tuple[PacketOpportunity, ...]]


@dataclass(frozen=True)
class ReceiverAction:
    key: tuple[int, int, int]
    active_receivers: tuple[int, ...]
    receiver_before: int
    receiver_after: int
    success: bool
    recoverable: bool


@dataclass(frozen=True)
class PolicyResult:
    policy_id: str
    mode: str
    probe_period: int | None
    probe_window: int | None
    actions: tuple[ReceiverAction, ...]
    metrics: Mapping[str, object]
    action_sha256: str
    admission_eligible: bool

    def __post_init__(self) -> None:
        if self.mode not in POLICY_MODES:
            raise ValueError("unknown UWA receiver policy mode")
        if _action_hash(self.actions) != self.action_sha256:
            raise ValueError("UWA receiver action hash mismatch")


def _action_hash(actions: Iterable[ReceiverAction]) -> str:
    rows = [
        [*row.key, list(row.active_receivers), row.receiver_before, row.receiver_after]
        for row in actions
    ]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def build_scheduled_update_proxy(source: JointLoad) -> Mapping[int, tuple[PacketOpportunity, ...]]:
    """Build every integer packet-ID opportunity inside receiver-2's observed segments.

    An absent row at both receivers is an unavailable application update. It is not labelled
    as radio loss because the source has no transmitter-side attempt log.
    """

    left_all = {row.key: row for row in source.receiver1}
    right = {row.key: row for row in source.receiver2}
    ranges: dict[tuple[int, int], tuple[int, int]] = {}
    for station in STATIONS:
        segments = sorted({row.segment for row in source.receiver2 if row.station == station})
        if not segments:
            raise ValueError("receiver-2 lacks a required UWA station")
        for segment in segments:
            ids = [
                row.packet_id for row in source.receiver2
                if row.station == station and row.segment == segment
            ]
            ranges[(station, segment)] = (min(ids), max(ids))
    left = {
        key: row for key, row in left_all.items()
        if key[:2] in ranges and ranges[key[:2]][0] <= key[2] <= ranges[key[:2]][1]
    }
    result: dict[int, tuple[PacketOpportunity, ...]] = {}
    for station in STATIONS:
        rows = []
        for segment in sorted(key[1] for key in ranges if key[0] == station):
            low, high = ranges[(station, segment)]
            rows.extend(
                PacketOpportunity(
                    station, segment, packet_id,
                    (station, segment, packet_id) in left,
                    (station, segment, packet_id) in right,
                )
                for packet_id in range(low, high + 1)
            )
        result[station] = tuple(rows)
    return result


def split_opportunities(
    opportunities: Mapping[int, tuple[PacketOpportunity, ...]],
) -> OpportunityPhases:
    fit, select, audit = {}, {}, {}
    for station in STATIONS:
        rows = opportunities[station]
        halfway = len(rows) // 2
        three_quarters = 3 * len(rows) // 4
        fit[station] = rows[:halfway]
        select[station] = rows[halfway:three_quarters]
        audit[station] = rows[three_quarters:]
        if not fit[station] or not select[station] or not audit[station]:
            raise ValueError("UWA receiver split is empty")
    return OpportunityPhases(fit, select, audit)


def filter_recoverable(
    rows: Mapping[int, tuple[PacketOpportunity, ...]],
) -> Mapping[int, tuple[PacketOpportunity, ...]]:
    return {station: tuple(row for row in values if row.recoverable) for station, values in rows.items()}


def fit_static_receivers(
    fit: Mapping[int, tuple[PacketOpportunity, ...]],
) -> Mapping[int, int]:
    result = {}
    for station in STATIONS:
        receiver1 = sum(row.receiver1_seen for row in fit[station])
        receiver2 = sum(row.receiver2_seen for row in fit[station])
        result[station] = 1 if receiver1 >= receiver2 else 2
    return result


def _metrics(actions: tuple[ReceiverAction, ...], *, block_packets: int) -> Mapping[str, object]:
    if block_packets <= 0 or not actions:
        raise ValueError("invalid UWA receiver metric population")
    opportunities = len(actions)
    successes = sum(row.success for row in actions)
    recoverable = sum(row.recoverable for row in actions)
    recoverable_success = sum(row.success and row.recoverable for row in actions)
    active_slots = sum(len(row.active_receivers) for row in actions)
    switches = sum(row.receiver_before != row.receiver_after for row in actions)
    per_station = {}
    blocks = []
    for station in STATIONS:
        local = [row for row in actions if row.key[0] == station]
        local_recoverable = sum(row.recoverable for row in local)
        local_success = sum(row.success for row in local)
        local_recoverable_success = sum(row.success and row.recoverable for row in local)
        per_station[str(station)] = {
            "opportunities": len(local),
            "successes": local_success,
            "failures": len(local) - local_success,
            "success_rate": local_success / len(local),
            "recoverable_opportunities": local_recoverable,
            "conditional_success_rate": local_recoverable_success / local_recoverable,
            "active_receiver_slots": sum(len(row.active_receivers) for row in local),
            "dual_probes": sum(len(row.active_receivers) == 2 for row in local),
            "switches": sum(row.receiver_before != row.receiver_after for row in local),
        }
        for start in range(0, len(local), block_packets):
            block = local[start:start + block_packets]
            blocks.append({
                "station": station,
                "block": start // block_packets,
                "opportunities": len(block),
                "failures": len(block) - sum(row.success for row in block),
                "recoverable": sum(row.recoverable for row in block),
                "conditional_failures": sum(row.recoverable and not row.success for row in block),
            })
    return {
        "opportunities": opportunities,
        "successes": successes,
        "failures": opportunities - successes,
        "success_rate": successes / opportunities,
        "failure_rate": 1.0 - successes / opportunities,
        "recoverable_opportunities": recoverable,
        "conditional_successes": recoverable_success,
        "conditional_failures": recoverable - recoverable_success,
        "conditional_success_rate": recoverable_success / recoverable,
        "conditional_failure_rate": 1.0 - recoverable_success / recoverable,
        "double_unavailable_or_nontransmission": opportunities - recoverable,
        "active_receiver_slots": active_slots,
        "active_receiver_slots_per_opportunity": active_slots / opportunities,
        "dual_probes": active_slots - opportunities,
        "dual_probe_rate": (active_slots - opportunities) / opportunities,
        "switches": switches,
        "per_station": per_station,
        "blocks": blocks,
    }


def simulate_policy(
    rows: Mapping[int, tuple[PacketOpportunity, ...]],
    static_receivers: Mapping[int, int],
    *,
    policy_id: str,
    mode: str,
    probe_period: int | None = None,
    probe_window: int | None = None,
    block_packets: int = 256,
    admission_eligible: bool = True,
) -> PolicyResult:
    if mode not in POLICY_MODES:
        raise ValueError("unknown UWA receiver policy")
    periodic = mode in ("periodic_probe_masked", "periodic_probe_adaptive")
    if periodic != (probe_period is not None and probe_window is not None):
        raise ValueError("periodic receiver policy parameters mismatch")
    if periodic and (probe_period <= 0 or probe_window <= 0):
        raise ValueError("invalid periodic receiver policy parameters")
    actions = []
    for station in STATIONS:
        active = static_receivers[station]
        history: deque[tuple[bool, bool]] = deque(maxlen=probe_window or 1)
        for ordinal, row in enumerate(rows[station]):
            before = active
            probe = periodic and ordinal % int(probe_period) == 0
            if mode == "both_receivers" or probe:
                active_receivers = (1, 2)
                success = row.recoverable
            else:
                chosen = 1 if mode == "always_receiver_1" else 2 if mode == "always_receiver_2" else active
                active_receivers = (chosen,)
                success = row.receiver1_seen if chosen == 1 else row.receiver2_seen
            if mode == "failure_switch" and not success:
                active = 3 - active
            elif mode == "periodic_probe_adaptive" and probe:
                history.append((row.receiver1_seen, row.receiver2_seen))
                score1 = sum(value[0] for value in history)
                score2 = sum(value[1] for value in history)
                if score1 > score2:
                    active = 1
                elif score2 > score1:
                    active = 2
            actions.append(ReceiverAction(
                row.key, active_receivers, before, active, bool(success), row.recoverable,
            ))
    frozen = tuple(actions)
    return PolicyResult(
        policy_id, mode, probe_period, probe_window, frozen,
        _metrics(frozen, block_packets=block_packets), _action_hash(frozen), admission_eligible,
    )


def select_periodic_policy(
    rows: Mapping[int, tuple[PacketOpportunity, ...]],
    static_receivers: Mapping[int, int],
    *,
    periods: tuple[int, ...],
    windows: tuple[int, ...],
    maximum_extra_fraction: float,
    block_packets: int,
    admission_eligible: bool,
) -> tuple[PolicyResult, tuple[Mapping[str, object], ...]]:
    if not 0.0 < maximum_extra_fraction < 1.0:
        raise ValueError("invalid UWA receiver probe budget")
    candidates = []
    table = []
    for period in periods:
        for window in windows:
            result = simulate_policy(
                rows, static_receivers,
                policy_id=f"periodic_probe_h{period}_w{window}",
                mode="periodic_probe_adaptive", probe_period=period, probe_window=window,
                block_packets=block_packets, admission_eligible=admission_eligible,
            )
            row = {
                "period": period, "window": window,
                "success_rate": result.metrics["success_rate"],
                "conditional_success_rate": result.metrics["conditional_success_rate"],
                "active_receiver_slots_per_opportunity": result.metrics["active_receiver_slots_per_opportunity"],
                "switches": result.metrics["switches"], "action_sha256": result.action_sha256,
            }
            table.append(row)
            if result.metrics["dual_probe_rate"] <= maximum_extra_fraction + 1.0e-12:
                candidates.append(result)
    if not candidates:
        raise ValueError("no UWA periodic policy satisfies the probe budget")
    selected = min(candidates, key=lambda result: (
        -float(result.metrics["success_rate"]),
        -float(result.metrics["conditional_success_rate"]),
        float(result.metrics["active_receiver_slots_per_opportunity"]),
        int(result.metrics["switches"]),
        int(result.probe_period or 0), int(result.probe_window or 0),
    ))
    return selected, tuple(table)


def packet_interval_profile(
    receiver1: tuple[ReceiverPacket, ...],
    fit: Mapping[int, tuple[PacketOpportunity, ...]],
) -> Mapping[str, object]:
    result = {}
    for station in STATIONS:
        fit_keys = {row.key for row in fit[station]}
        packets = sorted(
            (row for row in receiver1 if row.station == station and row.key in fit_keys),
            key=lambda row: (row.segment, row.packet_id),
        )
        ratios = []
        gaps = 0
        for prior, current in zip(packets, packets[1:]):
            if prior.segment != current.segment:
                continue
            packet_delta = current.packet_id - prior.packet_id
            time_delta = current.timestamp_seconds - prior.timestamp_seconds
            if packet_delta <= 0 or time_delta <= 0:
                raise ValueError("noncausal UWA receiver-1 packet order")
            ratios.append(time_delta / packet_delta)
            gaps += int(packet_delta > 1)
        values = np.asarray(ratios, dtype=np.float64)
        if not len(values):
            raise ValueError("no UWA receiver interval support")
        result[str(station)] = {
            "adjacent_observed_pairs": len(values), "packet_id_gap_pairs": gaps,
            "seconds_per_packet_id_quantiles": np.quantile(values, [.01, .5, .99]).tolist(),
        }
    return result


def paired_comparison(candidate: PolicyResult, reference: PolicyResult) -> Mapping[str, object]:
    if [row.key for row in candidate.actions] != [row.key for row in reference.actions]:
        raise ValueError("UWA receiver comparisons require an identical packet population")
    cf = int(candidate.metrics["failures"])
    rf = int(reference.metrics["failures"])
    ccf = int(candidate.metrics["conditional_failures"])
    rcf = int(reference.metrics["conditional_failures"])
    candidate_blocks = candidate.metrics["blocks"]
    reference_blocks = reference.metrics["blocks"]
    if len(candidate_blocks) != len(reference_blocks):
        raise ValueError("UWA receiver block pairing mismatch")
    deltas = [r["failures"] - c["failures"] for c, r in zip(candidate_blocks, reference_blocks, strict=True)]
    station_nonworse = sum(
        candidate.metrics["per_station"][str(station)]["failures"]
        <= reference.metrics["per_station"][str(station)]["failures"]
        for station in STATIONS
    )
    return {
        "failure_reduction": 1.0 - cf / rf if rf else None,
        "conditional_failure_reduction": 1.0 - ccf / rcf if rcf else None,
        "success_delta": int(candidate.metrics["successes"]) - int(reference.metrics["successes"]),
        "active_receiver_slot_delta": int(candidate.metrics["active_receiver_slots"]) - int(reference.metrics["active_receiver_slots"]),
        "switch_delta": int(candidate.metrics["switches"]) - int(reference.metrics["switches"]),
        "station_nonworse": station_nonworse,
        "blocks_positive_tied_negative": [
            sum(value > 0 for value in deltas),
            sum(value == 0 for value in deltas),
            sum(value < 0 for value in deltas),
        ],
    }


__all__ = [
    "OpportunityPhases", "PacketOpportunity", "PolicyResult", "ReceiverAction",
    "build_scheduled_update_proxy", "filter_recoverable", "fit_static_receivers",
    "packet_interval_profile", "paired_comparison", "select_periodic_policy",
    "simulate_policy", "split_opportunities",
]
