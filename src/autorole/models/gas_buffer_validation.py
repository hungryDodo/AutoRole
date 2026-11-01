"""Independent replay of the actor's declared live-payload event evidence."""
from copy import deepcopy
from numbers import Integral
import numpy as np
from autorole.data.gas_wire import decode_score

_SIZES = {"current_q_row": 288, "receiver_prediction": 170,
          "pending_feedback_payload": 15, "retained_score_packets": 46}


def _count(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
        raise ValueError("buffer counts must be nonnegative integers")
    return int(value)


def execution_schedule(rollout):
    if "ticks" not in rollout:
        return deepcopy(rollout.get("buffer_schedule"))
    schedule = []
    initialization = rollout.get("initialization")
    rows = ([initialization] if initialization is not None else []) + rollout["ticks"]
    for row in rows:
        packets = row["score_messages"]
        feedback = row["feedback_message"]
        if (not isinstance(packets, list) or any(not isinstance(p, bytes) or len(p) != 46 for p in packets)
                or row["report_count"] != len(packets)
                or feedback is not None and (not isinstance(feedback, bytes) or len(feedback) != 15)):
            raise ValueError("buffer schedule requires actual canonical packet lengths")
        if rollout.get("mode") == "PRESTIMULUS_FULL" and packets:
            decoded = [decode_score(packet) for packet in packets]
            if (row["tick"] != 20 or [packet["node_id"] for packet in decoded] != list(range(9))
                    or any(packet["tick"] != 20 or packet["branch"] != 1 for packet in decoded)):
                raise ValueError("prestimulus initialization packets must be nine full reports at20")
        schedule.append({"tick": row["tick"], "reports": len(packets), "feedback": feedback is not None})
    return schedule


def validate_buffer_record(record, *, mode, static_node, feature_digest, schedule, policy):
    """Replay ordered events against the fixed actor schedule, without NumPy RSS claims."""
    if not isinstance(record, dict) or record.get("schema") != "autorole.gas-runtime-buffers.v1":
        raise ValueError("unknown runtime buffer schema")
    binding = {"actor_mode": mode, "selected_static_node": static_node,
               "model_execution": "frozen nine-node actor", "input_feature_sha256": feature_digest}
    if (record.get("mode") != mode or record.get("selected_static_node") != static_node
            or record.get("trace_binding") != binding or record.get("readout_horizon_ticks") != 60):
        raise ValueError("runtime buffer trace binding differs from actor")
    components = {"current_q_row_i8_9x32": 288, "receiver_prediction_mean_logits_f64_10": 80,
                  "receiver_prediction_probabilities_f64_10": 80, "receiver_prediction_codes_u8_10": 10,
                  "pending_feedback_payload": 15, "retained_score_packet": 46}
    if (record.get("component_bytes") != components or record.get("units") != "bytes"
            or any(_count(v) != v for v in record["component_bytes"].values())):
        raise ValueError("runtime buffer sizes/units differ from canonical payloads")
    if any(record.get(k) is not True for k in ("logical_highwater_not_observed_rss", "aliases_initial_empty", "aliases_final_empty")):
        raise ValueError("logical liveness cannot assert physical memory or retain aliases")
    prestimulus = mode == "PRESTIMULUS_FULL"
    schedule_length = 61 if prestimulus else 60
    first_tick = 20 if prestimulus else 21
    if not isinstance(schedule, list) or len(schedule) != schedule_length:
        raise ValueError("runtime buffer schedule must retain all60readouts")
    one_shot = prestimulus or mode in {"CONTEXT_ONLY", "CONTEXT_ONLY_FULL"}
    for offset, row in enumerate(schedule):
        reports = _count(row["reports"])
        expected_feedback = mode == "DIRECT_CONTEXT_H1" or mode == "HELD_CONTEXT_H8" and offset % 8 == 0
        expected_reports = 1 if mode == "BEST_STATIC" else 9 if not one_shot or offset == 0 else 0
        if (row["tick"] != first_tick+offset or row["feedback"] is not expected_feedback
                or reports > 9 or (mode != "LOCAL_CACHE" and reports != expected_reports)
                or mode == "LOCAL_CACHE" and offset == 0 and reports != 9):
            raise ValueError("runtime buffer schedule violates the frozen mode")
    if (sum(row["reports"] for row in schedule) != policy["score_messages"]
            or 9*sum(row["feedback"] for row in schedule) != policy["feedback_messages"]):
        raise ValueError("runtime buffer schedule disagrees with wire counters")
    ticks = record.get("per_tick")
    terminal = mode == "DIRECT_CONTEXT_H1"
    if not isinstance(ticks, list) or len(ticks) != schedule_length+int(terminal):
        raise ValueError("runtime buffer terminal lifetime is missing or duplicated")
    live = dict.fromkeys(_SIZES, 0)
    aliases = {}
    highwater = 0
    for offset, tick_record in enumerate(ticks):
        if _count(tick_record.get("tick")) != first_tick+offset: raise ValueError("buffer event tick order differs")
        events = tick_record.get("events")
        if not isinstance(events,list): raise ValueError("ordered buffer events are missing")
        for event in events:
            if not isinstance(event,dict): raise ValueError("buffer event must be a record")
            op = event.get("op")
            if op == "set":
                if (set(event) != {"op","component","count","bytes"} or event["component"] not in _SIZES
                        or _count(event["count"]) > 1 or _count(event["bytes"]) != _SIZES[event["component"]]*event["count"]):
                    raise ValueError("buffer set event has invalid payload units")
            elif op not in {"alias","release_alias"} or set(event) != {"op","alias","target"}:
                raise ValueError("unknown buffer lifetime operation")
        for field in ("peak_components","end_live_components"):
            values = tick_record.get(field)
            if not isinstance(values,dict) or set(values) != set(_SIZES): raise ValueError("buffer component vector is partial")
            for name,value in values.items():
                if _count(value) > _SIZES[name]: raise ValueError("buffer slot exceeds the source capacity")
        peak, peak_components = sum(live.values()), dict(live)
        expected_events = []
        def set_slot(name, count):
            nonlocal peak, peak_components, highwater
            value = _SIZES[name]*count
            if live[name] == value: return
            if not count and name in aliases.values(): raise ValueError("canonical buffer released with a live alias")
            live[name] = value
            expected_events.append({"op":"set", "component":name, "count":count, "bytes":value})
            total = sum(live.values())
            if total >= peak: peak, peak_components = total, dict(live)
            highwater = max(highwater, total)
        set_slot("pending_feedback_payload",0)
        if offset < schedule_length:
            active_input = not one_shot or offset == 0
            if active_input: set_slot("current_q_row",1)
            for _ in range(schedule[offset]["reports"]):
                set_slot("retained_score_packets",1); set_slot("retained_score_packets",0)
            set_slot("current_q_row",0)
            if active_input:
                set_slot("receiver_prediction",1)
                if one_shot:
                    aliases["held_prediction"] = "receiver_prediction"
                    expected_events.append({"op":"alias", "alias":"held_prediction", "target":"receiver_prediction"})
            if schedule[offset]["feedback"]: set_slot("pending_feedback_payload",1)
            if not one_shot: set_slot("receiver_prediction",0)
            elif offset == schedule_length-1:
                del aliases["held_prediction"]
                expected_events.append({"op":"release_alias", "alias":"held_prediction", "target":"receiver_prediction"})
                set_slot("receiver_prediction",0)
        if (tick_record.get("events") != expected_events or _count(tick_record.get("peak_bytes")) != peak
                or tick_record.get("peak_components") != peak_components or tick_record.get("end_live_components") != live):
            raise ValueError("runtime buffer events/peaks do not replay from source schedule")
        highwater = max(highwater, peak)
    if aliases or any(live.values()) or _count(record.get("logical_highwater_bytes")) != highwater:
        raise ValueError("runtime buffers must close the trial with the replayed highwater")
    return deepcopy(record)
