"""Validate the selected-node feature-to-actor payload ownership schedule.

The schedule concerns logical arrays and copies in the executed wrapper. It
does not count NumPy internals, Python object retention, or physical memory.
"""
from copy import deepcopy
from collections.abc import Mapping


def _integer(value, field):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"invalid wrapper {field}")
    return value


def validate_wrapper_payload_record(record, *, mode, selected_nodes, readout_ticks, feature_digest):
    """Replay the fixed ownership/copy schedule against the actual frontend."""
    if not isinstance(record, Mapping):
        raise ValueError("wrapper payload record must be a mapping")
    record = deepcopy(dict(record))
    if (record.get("schema") != "autorole.gas-wrapper-payloads.v1"
            or record.get("mode") != mode or record.get("selected_nodes") != selected_nodes
            or record.get("features_sha256") != feature_digest
            or record.get("units") != {"bytes": "logical_payload_bytes", "tick": "readout_tick"}):
        raise ValueError("wrapper payload binding or units differ from frontend")
    if record.get("scope") != {
        "payload": "current selected frontend q32 arrays until copied into one actor row",
        "raw_source": "caller owns the native-bin iterable; token/normalization/digest/parser storage remains outside this subset",
        "excludes": "sample/token/normalization/parser buffers, NumPy/Python internals, frontend persistent state, actor row after return, and audit-record storage",
        "physical_memory_claim": False,
    }:
        raise ValueError("wrapper payload scope is not the executed subset")
    for node in record["selected_nodes"]:
        _integer(node, "selected node")
    rows = record.get("per_readout")
    if not isinstance(rows, list) or len(rows) != len(readout_ticks):
        raise ValueError("wrapper readout horizon differs from actual frontend")
    n = len(selected_nodes)
    for tick, row in zip(readout_ticks, rows):
        if not isinstance(row, Mapping):
            raise ValueError("wrapper readout must be a mapping")
        events = []
        for node in selected_nodes:
            events.append({"event": "produce_node_feature", "node_id": node, "bytes": 32})
        events.append({"event": "allocate_actor_row", "bytes": 288})
        # Each selected feature is released immediately after its own copy.
        for node in selected_nodes:
            events.append({"event": "copy_node_feature", "node_id": node, "bytes": 32})
            events.append({"event": "release_node_feature", "node_id": node, "bytes": 32})
        events.append({"event": "return_actor_row", "bytes": 288})
        actual_events = row.get("events")
        if not isinstance(actual_events, list):
            raise ValueError("wrapper events must be a list")
        for event in actual_events:
            if not isinstance(event, Mapping):
                raise ValueError("wrapper event must be a mapping")
            _integer(event.get("bytes"), "event bytes")
            if "node_id" in event:
                _integer(event["node_id"], "event node")
        expected = {"tick": tick, "events": events, "peak_payload_bytes": 32*n+288,
                    "end_wrapper_owned_bytes": 0, "transferred_actor_bytes": 288,
                    "copy_read_bytes": 32*n, "copy_write_bytes": 288+32*n}
        for key in expected.keys()-{"events"}:
            _integer(row.get(key), key)
        if dict(row) != expected:
            raise ValueError("wrapper payload lifecycle/copies differ from execution schedule")
    totals = record.get("totals")
    if not isinstance(totals, Mapping):
        raise ValueError("wrapper totals must be a mapping")
    if set(totals) != {"copy_read_bytes", "copy_write_bytes", "transferred_actor_bytes", "logical_highwater_bytes"}:
        raise ValueError("wrapper total schema differs from execution")
    for key in ("copy_read_bytes", "copy_write_bytes"):
        if _integer(totals.get(key), key) != sum(row[key] for row in rows):
            raise ValueError("wrapper copy totals disagree with readouts")
    if _integer(totals.get("transferred_actor_bytes"), "transferred bytes") != 288*len(rows):
        raise ValueError("wrapper transfer total differs from readouts")
    if _integer(totals.get("logical_highwater_bytes"), "highwater") != (32*n+288 if rows else 0):
        raise ValueError("wrapper payload highwater differs from event replay")
    return record
