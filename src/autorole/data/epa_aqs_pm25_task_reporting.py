"""Logical one-hop paid local-state reporting; not a measured radio protocol."""
from __future__ import annotations

import struct
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np

from autorole.data.epa_aqs_pm25_paid_history import _integer
from autorole.data.epa_aqs_pm25_partial_history import rolling_truth
from autorole.data.epa_aqs_pm25_partial_history_metrics import episode_table
from autorole.data.epa_aqs_pm25_rendezvous import PROMISE_POLICIES, LEASE_POLICIES, RENDEZVOUS_POLICIES, Rendezvous

UNKNOWN, NEGATIVE, POSITIVE = 0, 1, 2
DATA = struct.Struct("<IBBH")
ACK = struct.Struct("<BH")
HEADER_BYTES = 8
DATA_BYTES, ACK_BYTES = DATA.size + HEADER_BYTES, ACK.size + HEADER_BYTES
POLICIES = ("periodic", "transition", "transition_heartbeat")
REFRESH_POLICIES = ("age_refresh", "public_refresh", "transition_heartbeat")
POSITIVE_POLICIES = ("transition", "transition_heartbeat", "positive_heartbeat")


def local_task_states(raw):
    """Causal 24-hour origin-local flag; all N source samples are charged."""
    if np.iscomplexobj(raw):
        raise ValueError("local values must be real")
    values = np.asarray(raw, dtype=float)
    if values.ndim != 2 or not values.shape[0] or not values.shape[1] or np.isinf(values).any():
        raise ValueError("local values must be nonempty real T-by-N, with NaN missingness")
    finite = np.isfinite(values)
    counts = np.vstack((np.zeros((1, values.shape[1]), dtype=int), np.cumsum(finite, axis=0)))
    sums = np.vstack((np.zeros((1, values.shape[1])), np.cumsum(np.where(finite, values, 0.), axis=0)))
    result = np.zeros(values.shape, dtype=np.uint8)
    for hour in range(23, len(values)):
        count = counts[hour + 1] - counts[hour - 23]
        total = sums[hour + 1] - sums[hour - 23]
        valid = count >= 18
        result[hour, valid] = np.where(total[valid] / count[valid] / 15. >= 1., POSITIVE, NEGATIVE)
    return result


def reporting_replay(states, *, budget, policy, data_erased, ack_erased, heartbeat=6, expiry=6,
                     rendezvous=None, beacon_erased=None):
    """TDMA send decisions depend only on own flag, acknowledged state and clock."""
    states = np.asarray(states)
    if (states.ndim != 2 or states.dtype != np.uint8 or not states.shape[0]
            or not 2 <= states.shape[1] <= 256 or states.shape[0] > 2**32
            or np.any(states > POSITIVE)):
        raise ValueError("states must be nonempty uint8 T-by-N flags, N=2..256 and uint32 clock")
    budget = _integer(budget, "budget", minimum=1)
    heartbeat = _integer(heartbeat, "heartbeat", minimum=1)
    expiry = _integer(expiry, "expiry", minimum=1)
    hours, nodes = states.shape
    if budget > nodes or policy not in (*POLICIES, *REFRESH_POLICIES, *POSITIVE_POLICIES):
        raise ValueError("invalid reporting budget or policy")
    if policy == "public_refresh" and (nodes % budget or heartbeat % (nodes // budget)):
        raise ValueError("public refresh requires a compatible TDMA calendar")
    data_erased, ack_erased = np.asarray(data_erased), np.asarray(ack_erased)
    if (data_erased.shape != states.shape or ack_erased.shape != states.shape
            or data_erased.dtype != np.bool_ or ack_erased.dtype != np.bool_):
        raise ValueError("erasure tapes must be boolean T-by-N")
    if rendezvous is not None and (policy != 'positive_heartbeat' or heartbeat != 6 or expiry != 6):
        raise ValueError('rendezvous requires positive heartbeat and six-hour expiry')
    if rendezvous is None and beacon_erased is not None:
        raise ValueError('beacon tape requires rendezvous')
    controller = Rendezvous(rendezvous, states.shape, budget, beacon_erased) if rendezvous is not None else None
    sent = np.zeros(states.shape, dtype=bool)
    delivered = np.zeros(states.shape, dtype=bool)
    acknowledged = np.zeros(states.shape, dtype=bool)
    cache_history = np.zeros(states.shape, dtype=np.uint8)
    age_history = np.full(states.shape, -1, dtype=np.int64)
    sequence_history = np.full(states.shape, -1, dtype=np.int64)
    cache = np.zeros(nodes, dtype=np.uint8)
    received_at = np.full(nodes, -1, dtype=np.int64)
    ack_flag = np.full(nodes, -1, dtype=np.int16)
    ack_time = np.full(nodes, -1, dtype=np.int64)
    pending = np.zeros(nodes, dtype=bool)
    sequence = np.zeros(nodes, dtype=np.uint16)
    for hour in range(hours):
        expired = (received_at >= 0) & (hour - received_at >= expiry)
        cache[expired], received_at[expired] = UNKNOWN, -1
        if controller:
            controller.begin(hour, cache, states[hour], ack_flag, pending)
        for j in range(budget):
            node = controller.owner(hour, j) if controller else (budget * hour + j) % nodes
            flag = int(states[hour, node])
            changed = flag != ack_flag[node]
            due = ack_time[node] < 0 or hour - ack_time[node] >= heartbeat
            scheduled = (policy == "periodic"
                         or (policy in ("transition", "transition_heartbeat", "positive_heartbeat") and changed)
                         or (policy in ("transition_heartbeat", "age_refresh") and due)
                         or (policy == "positive_heartbeat" and flag == POSITIVE and due)
                         or (policy == "public_refresh" and hour % heartbeat == node // budget))
            wants = bool(pending[node] or scheduled)
            if controller and not controller.slot(hour, j, node, wants, flag):
                controller.transaction(hour, j, node, False, False)
                continue
            if not wants:
                continue
            if controller:
                controller.attempt(node, flag)
            pending[node] = True
            seq = int(sequence[node])
            sequence[node] = (seq + 1) % 65536
            DATA.pack(hour, node, flag, seq)
            sent[hour, node] = True
            sequence_history[hour, node] = seq
            if data_erased[hour, node] or (controller and not controller.awake[-1]):
                if controller:
                    controller.transaction(hour, j, node, True, False)
                continue
            delivered[hour, node] = True
            if controller:
                controller.transaction(hour, j, node, True, True)
            cache[node], received_at[node] = flag, hour
            ACK.pack(node, seq)
            deadline = controller.offer_ack(hour, node, cache) if controller else 0
            if rendezvous == 'ack_promise2':
                struct.pack('<I', deadline)
            if not ack_erased[hour, node]:
                acknowledged[hour, node] = True
                ack_flag[node], ack_time[node] = flag, hour
                pending[node] = False
                if controller:
                    controller.acknowledge(hour, node, flag, deadline)
        cache_history[hour] = cache
        age_history[hour] = np.where(received_at >= 0, hour - received_at, -1)
    data_attempts, data_successes = int(sent.sum()), int(delivered.sum())
    ack_successes = int(acknowledged.sum())
    ack_payload_bytes = ACK.size + (4 if rendezvous == 'ack_promise2' else 0)
    ack_frame_bytes = ack_payload_bytes + HEADER_BYTES
    result = {
        "policy": policy, "budget": budget, "heartbeat": heartbeat, "expiry": expiry,
        "send_masks": sent.tolist(), "delivered_masks": delivered.tolist(),
        "ack_masks": acknowledged.tolist(), "sequence_numbers": sequence_history.tolist(),
        "cache_states": cache_history.tolist(), "receiver_ages": age_history.tolist(),
        "alarm": (np.sum(cache_history == POSITIVE, axis=1) >= 2).tolist(),
        "cost": {"local_sensing_attempts": hours * nodes, "local_state_updates": hours * nodes,
                 "data_tx_attempts": data_attempts, "data_rx_successes": data_successes,
                 "data_tx_bytes": data_attempts * DATA_BYTES, "data_rx_bytes": data_successes * DATA_BYTES,
                 "ack_tx_attempts": data_successes, "ack_rx_successes": ack_successes,
                 "ack_tx_bytes": data_successes * ack_frame_bytes, "ack_rx_bytes": ack_successes * ack_frame_bytes,
                 "data_tx_payload_bytes": data_attempts * DATA.size,
                 "data_tx_header_bytes": data_attempts * HEADER_BYTES,
                 "data_rx_payload_bytes": data_successes * DATA.size,
                 "data_rx_header_bytes": data_successes * HEADER_BYTES,
                 "ack_tx_payload_bytes": data_successes * ack_payload_bytes,
                 "ack_tx_header_bytes": data_successes * HEADER_BYTES,
                 "ack_rx_payload_bytes": ack_successes * ack_payload_bytes,
                 "ack_rx_header_bytes": ack_successes * HEADER_BYTES,
                 "data_losses": data_attempts - data_successes,
                 "ack_losses": data_successes - ack_successes,
                 "ack_timeouts": data_attempts - ack_successes,
                 "source_ack_listen_slots": data_attempts, "sink_data_listen_slots": hours * budget,
                 "sink_listen_without_data_delivery": hours * budget - data_successes,
                 "relay_transmissions": 0},
        "wire": {"data_payload_bytes": DATA.size, "ack_payload_bytes": ack_payload_bytes,
                 "synthetic_header_bytes": HEADER_BYTES, "data_frame_bytes": DATA_BYTES,
                 "ack_frame_bytes": ack_frame_bytes, "sequence_modulus": 65536,
                 "topology": "logical_one_hop_no_relays_not_measured_radio"},
        "scope_warnings": ["nonalarm_not_negative_certificate", "cached_state_not_current_truth",
                           "synthetic_transport_not_measured_radio_or_energy",
                           "transition_only_nonrefreshing_expiry_ablation_not_coordination_benefit"],
    }
    if controller:
        detail = controller.finish()
        result['rendezvous'] = detail
        result['cost']['sink_data_listen_slots'] = detail['cost']['sink_data_listen_slots']
        result['cost']['sink_listen_without_data_delivery'] = detail['cost']['sink_data_listen_slots'] - data_successes
    return result


def _metrics(valid, event, alarm, months):
    episodes = episode_table(SimpleNamespace(field_valid=valid, field_event=event), alarm, months)
    eligible = [r for r in episodes["rows"] if r["known_onset"]
                and (not r["right_censored"] or r["observed_duration_hours"] >= 7)]
    early = [r for r in episodes["rows"] if r["known_onset"] and r["right_censored"]
             and r["observed_duration_hours"] < 7 and r["detected_by"]["6"]]
    return {"fn": int(np.sum(valid & event & ~alarm)), "fp": int(np.sum(valid & ~event & alarm)),
            "positive_valid": int(np.sum(valid & event)), "negative_valid": int(np.sum(valid & ~event)),
            "invalid": int((~valid).sum()), "episodes": episodes, "evaluable_onsets": len(eligible),
            "evaluable_detected_within6h": sum(r["detected_by"]["6"] for r in eligible),
            "censored_short_early_hits": len(early)}


def evaluate_reporting(calibration, probe, *, seeds=(2026101904, 2026101905, 2026101906),
                       erasure_probabilities=(0., .2), budget=4, heartbeat=6, expiry=6,
                       policies=POLICIES, control_policy="periodic", rendezvous=False):
    """Cold phase replays with paired independent synthetic data/ACK erasure tapes."""
    phases = {}
    node_ids = tuple(calibration.node_ids)
    if tuple(probe.node_ids) != node_ids:
        raise ValueError("phase node identities differ")
    for name, trace in (("calibration", calibration), ("probe", probe)):
        values, observed = np.asarray(trace.values), np.asarray(trace.observed)
        if (values.ndim != 2 or observed.shape != values.shape or observed.dtype != np.bool_
                or values.shape[1] != len(node_ids) or len(trace.timestamps_gmt) != len(values)
                or not np.isfinite(values[observed]).all()):
            raise ValueError("invalid phase trace")
        raw = np.where(observed, values, np.nan)
        flags = local_task_states(raw)
        truth = rolling_truth(SimpleNamespace(values=raw, observed=observed, node_ids=node_ids,
                                              timestamps_gmt=trace.timestamps_gmt))
        if (not np.array_equal(flags != UNKNOWN, truth.node_valid)
                or not np.array_equal(flags == POSITIVE, truth.node_valid & (truth.severity >= 1.))):
            raise ValueError("local flags differ from rolling truth")
        valid = truth.field_valid.copy()
        valid[:24] = False
        phases[name] = {"hours": len(values), "node_ids": list(node_ids),
            "timestamps_gmt": [stamp.isoformat() for stamp in trace.timestamps_gmt],
            "local_flags": flags, "truth_valid": valid, "truth_event": truth.field_event & valid,
            "local_sensing_successes": int(observed.sum())}
    return evaluate_flag_reporting(phases, seeds=seeds, erasure_probabilities=erasure_probabilities,
                                   budget=budget, heartbeat=heartbeat, expiry=expiry,
                                   policies=policies, control_policy=control_policy, rendezvous=rendezvous)


def evaluate_flag_reporting(phases, *, seeds=(2026101904, 2026101905, 2026101906),
                            erasure_probabilities=(0., .2), budget=4, heartbeat=6, expiry=6,
                            policies=POLICIES, control_policy="periodic", rendezvous=False):
    """Replay saved origin flags, with truth used only by the evaluator."""
    seeds = tuple(_integer(seed, "seed", minimum=0) for seed in seeds)
    probabilities = tuple(float(p) for p in erasure_probabilities)
    policies = tuple(policies)
    if (not policies or len(set(policies)) != len(policies)
            or any(policy not in (PROMISE_POLICIES if rendezvous else (*POLICIES, *REFRESH_POLICIES, *POSITIVE_POLICIES)) for policy in policies)
            or control_policy not in policies):
        raise ValueError("invalid reporting policy matrix or control")
    if (not seeds or len(set(seeds)) != len(seeds) or not probabilities
            or len(set(probabilities)) != len(probabilities)
            or any(not np.isfinite(p) or not 0 <= p <= 1 for p in probabilities)):
        raise ValueError("seeds and erasure probabilities must be distinct and valid")
    if set(phases) != {"calibration", "probe"}:
        raise ValueError("saved phase identities changed")
    results, node_ids = {}, tuple(phases["calibration"]["node_ids"])
    for phase_index, name in enumerate(("calibration", "probe")):
        phase = phases[name]
        raw_flags = phase["local_flags"]
        flags = np.asarray(raw_flags)
        if not isinstance(raw_flags, np.ndarray) and flags.dtype.kind in "iu" and np.all((flags >= 0) & (flags <= 2)):
            flags = flags.astype(np.uint8)
        valid, event = np.asarray(phase["truth_valid"]), np.asarray(phase["truth_event"])
        stamps = [datetime.fromisoformat(stamp) for stamp in phase["timestamps_gmt"]]
        if (flags.ndim != 2 or flags.dtype != np.uint8 or not len(flags) or flags.shape[1] != len(node_ids)
                or len(node_ids) < 2 or len(set(node_ids)) != len(node_ids) or tuple(phase["node_ids"]) != node_ids
                or phase["hours"] != len(flags) or len(stamps) != len(flags) or np.any(flags > POSITIVE)
                or valid.shape != (len(flags),) or event.shape != valid.shape
                or valid.dtype != np.bool_ or event.dtype != np.bool_ or np.any(event & ~valid)
                or valid[:24].any() or any(b - a != timedelta(hours=1) for a, b in zip(stamps, stamps[1:]))):
            raise ValueError("invalid saved phase identity, flags, truth or clock")
        expected_valid = np.sum(flags != UNKNOWN, axis=1) >= 2
        expected_valid[:24] = False
        if not np.array_equal(valid, expected_valid) or not np.array_equal(event, valid & (np.sum(flags == POSITIVE, axis=1) >= 2)):
            raise ValueError("saved truth differs from local flags")
        successes = _integer(phase["local_sensing_successes"], "local_sensing_successes", minimum=0)
        if successes > flags.size:
            raise ValueError("saved sensing successes exceed attempts")
        months = [stamp.strftime("%Y-%m") for stamp in stamps]
        rows, comparisons = [], []
        for seed in seeds:
            tapes = [np.random.default_rng(np.random.SeedSequence([seed, phase_index, stream])).random(flags.shape)
                     for stream in (0, 1, 2) if rendezvous or stream != 2]
            for probability in probabilities:
                paired = {}
                for policy in policies:
                    options = {'rendezvous': policy, 'beacon_erased': tapes[2] < probability} if rendezvous else {}
                    replay = reporting_replay(flags, budget=budget, policy='positive_heartbeat' if rendezvous else policy,
                        data_erased=tapes[0] < probability, ack_erased=tapes[1] < probability,
                        heartbeat=heartbeat, expiry=expiry, **options)
                    if rendezvous:
                        replay['source_policy'], replay['policy'] = 'positive_heartbeat', policy
                    replay.update(_metrics(valid, event, np.asarray(replay["alarm"], dtype=bool), months))
                    replay.update(seed=seed, erasure_probability=probability)
                    replay["cost"]["local_sensing_successes"] = successes
                    rows.append(replay)
                    paired[policy] = replay
                control = paired[control_policy]
                for policy in (policy for policy in policies if policy != control_policy):
                    candidate = paired[policy]
                    fn, fp = candidate["fn"] - control["fn"], candidate["fp"] - control["fp"]
                    total = lambda row: row["cost"]["data_tx_bytes"] + row["cost"]["ack_tx_bytes"] + (row['rendezvous']['cost']['beacon_tx_bytes'] if rendezvous else 0)
                    comparisons.append({"seed": seed, "erasure_probability": probability, "policy": policy,
                        "fn_delta": fn, "fp_delta": fp,
                        "total_tx_bytes_delta": total(candidate) - total(control),
                        "total_tx_bytes_relative_change": total(candidate) / total(control) - 1.,
                        "sink_data_listen_slots_delta": candidate['cost']['sink_data_listen_slots'] - control['cost']['sink_data_listen_slots'],
                        "evaluable_detected_within6h_delta": candidate["evaluable_detected_within6h"] - control["evaluable_detected_within6h"],
                        "data_tx_bytes_delta": candidate["cost"]["data_tx_bytes"] - control["cost"]["data_tx_bytes"],
                        "ack_tx_bytes_delta": candidate["cost"]["ack_tx_bytes"] - control["cost"]["ack_tx_bytes"],
                        "source_ack_listen_slots_delta": candidate["cost"]["source_ack_listen_slots"] - control["cost"]["source_ack_listen_slots"],
                        "strict_error_pareto": fn <= 0 and fp <= 0 and (fn < 0 or fp < 0)})
        no_message = _metrics(valid, event, np.zeros(len(valid), dtype=bool), months)
        no_message.update(data_tx_bytes=0, local_sensing_attempts=int(flags.size), local_state_updates=int(flags.size))
        ideal = _metrics(valid, event, np.sum(flags == POSITIVE, axis=1) >= 2, months)
        results[name] = {"hours": len(flags), "node_ids": list(node_ids),
            "timestamps_gmt": [stamp.isoformat() for stamp in stamps],
            "truth_valid": valid.tolist(), "truth_event": event.tolist(), "local_flags": flags.tolist(),
            "rows": rows, "comparisons": comparisons, "no_message": no_message,
            "all_report_ideal_unmatched_budget": ideal}
    return {"phases": results, "seeds": list(seeds), "erasure_probabilities": list(probabilities),
            "scope_warnings": ["synthetic_one_hop_not_measured_radio_or_energy", "no_learning_or_refitting",
                               "all_nodes_sensed", "ideal_all_report_not_matched_budget",
                               "transition_only_nonrefreshing_expiry_ablation_not_coordination_benefit",
                               "zero_erasure_seed_replays_not_independent_replicates"]}
