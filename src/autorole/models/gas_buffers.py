"""Logical live-payload tracking for frozen gas actor executions.

This is deliberately limited to logical source-dataflow payloads.  It excludes
Python objects, allocator overhead, NumPy/kernel scratch, model parameters,
and the returned audit trace; it is not a distributed radio-timing or physical
peak-RAM model.
"""
from __future__ import annotations


_SIZES = {"current_q_row": 9 * 32, "receiver_prediction": 10 * 8 + 10 * 8 + 10,
          "pending_feedback_payload": 15, "retained_score_packets": 46}


class RuntimeBufferTracker:
    def __init__(self):
        self._live = {name: 0 for name in _SIZES}
        self._ticks: list[dict[str, object]] = []
        self._events: list[dict[str, object]] = []
        self._aliases: dict[str, str] = {}
        self._tick: int | None = None
        self._peak_bytes = 0
        self._peak_components = dict(self._live)
        self._highwater = 0

    def begin_tick(self, tick: int) -> None:
        if self._tick is not None:
            raise RuntimeError("runtime buffer tick was not closed")
        self._tick = tick
        self._peak_bytes = self._total()
        self._peak_components = dict(self._live)
        self._events = []
        self._observe()

    def set_count(self, name: str, count: int) -> None:
        if self._tick is None or name not in _SIZES or isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("invalid logical buffer update")
        if count == 0 and any(target == name for target in self._aliases.values()):
            raise RuntimeError("cannot release canonical buffer while an alias is live")
        if self._live[name] == _SIZES[name] * count:
            return  # No allocation/release event for an unchanged logical slot.
        self._live[name] = _SIZES[name] * count
        self._events.append({"op": "set", "component": name, "count": count, "bytes": self._live[name]})
        self._observe()

    def alias(self, name: str, target: str) -> None:
        if self._tick is None or not name or name in self._aliases or target not in _SIZES or not self._live[target]:
            raise ValueError("invalid logical buffer alias")
        self._aliases[name] = target
        self._events.append({"op": "alias", "alias": name, "target": target})

    def release_alias(self, name: str) -> None:
        if self._tick is None or name not in self._aliases:
            raise ValueError("unknown logical buffer alias")
        target = self._aliases.pop(name)
        self._events.append({"op": "release_alias", "alias": name, "target": target})

    def end_tick(self) -> None:
        if self._tick is None:
            raise RuntimeError("runtime buffer tick was not started")
        self._ticks.append({"tick": self._tick, "peak_bytes": self._peak_bytes,
                            "peak_components": dict(self._peak_components),
                            "end_live_components": dict(self._live), "events": list(self._events)})
        self._tick = None

    def _total(self) -> int:
        return sum(self._live.values())

    def live_payloads(self) -> dict[str, int]:
        """Snapshot named production slots for a coexisting source phase."""
        return dict(self._live)

    def _observe(self) -> None:
        from .gas_joined_payloads import active
        joined=active()
        if joined is not None:joined.runtime(self._live,tick=self._tick)
        total = self._total()
        if total >= self._peak_bytes:
            self._peak_bytes, self._peak_components = total, dict(self._live)
        self._highwater = max(self._highwater, total)

    def record(self, *, mode: str, selected_static_node: int | None,
               input_feature_sha256: str | None = None) -> dict[str, object]:
        if self._tick is not None:
            raise RuntimeError("runtime buffer record requested during a tick")
        if self._aliases:
            raise RuntimeError("runtime buffer aliases must be released before recording")
        return {"schema": "autorole.gas-runtime-buffers.v1", "mode": mode,
                "selected_static_node": selected_static_node, "readout_horizon_ticks": 60,
                "trace_binding": {"actor_mode": mode, "selected_static_node": selected_static_node,
                                  "model_execution": "frozen nine-node actor",
                                  "input_feature_sha256": input_feature_sha256},
                "component_bytes": {"current_q_row_i8_9x32": _SIZES["current_q_row"],
                                    "receiver_prediction_mean_logits_f64_10": 80,
                                    "receiver_prediction_probabilities_f64_10": 80,
                                    "receiver_prediction_codes_u8_10": 10,
                                    "pending_feedback_payload": _SIZES["pending_feedback_payload"],
                                    "retained_score_packet": _SIZES["retained_score_packets"]},
                "per_tick": list(self._ticks), "logical_highwater_bytes": self._highwater,
                "logical_highwater_not_observed_rss": True,
                "aliases_initial_empty": True, "aliases_final_empty": True,
                "units": "bytes", "lifetime_assumptions": {
                    "current_q_row": "from actor fetch through node report construction",
                    "retained_score_packets": "one reusable sender payload from encode through immediate receiver ingest; audit report lists are excluded",
                    "receiver_prediction": "one current prediction; held one-shot prediction aliases canonical_object_ref receiver_prediction and is counted once",
                    "pending_feedback_payload": "from feedback serialization until next-tick or explicit t81 delivery"},
                "excludes": "audit trace retention, Python objects, allocator overhead, model/state memory, node frontend outputs, wrapper copies, NumPy/kernel scratch, compiled stack, distributed radio timing, and physical RAM claims"}


__all__ = ["RuntimeBufferTracker"]
