from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable, Iterable, Mapping


CANONICAL_TRACE_SCHEMA = "autorole.network"
CANONICAL_TRACE_VERSION = 1
TraceRecord = dict[str, object]
TraceSink = Callable[[TraceRecord], None]


def canonical_json_line(record: Mapping[str, object]) -> str:
    """Serialize one trace record with stable ordering for hashing and replay."""

    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class CanonicalTraceEmitter:
    """Add stable provenance fields to backend-specific network events."""

    def __init__(
        self,
        *,
        run_id: str,
        seed: int,
        backend: str,
        backend_version: int,
        sink: TraceSink | None = None,
        context: Mapping[str, object] | None = None,
    ) -> None:
        self.run_id = str(run_id)
        self.seed = int(seed)
        self.backend = str(backend)
        self.backend_version = int(backend_version)
        self.sink = sink
        self.context = dict(context or {})
        self._event_id = 0
        self._reserved = {
            "schema",
            "schema_version",
            "run_id",
            "backend",
            "backend_version",
            "seed",
            "event_id",
            "time_us",
            "event",
        }
        overlap = self._reserved.intersection(self.context)
        if overlap:
            raise ValueError(f"trace context overrides reserved fields: {sorted(overlap)}")

    def emit(self, event: str, time_us: int, **fields: object) -> TraceRecord:
        if int(time_us) < 0:
            raise ValueError("trace time_us must be non-negative")
        overlap = self._reserved.intersection(fields)
        if overlap:
            raise ValueError(f"trace event overrides reserved fields: {sorted(overlap)}")
        record: TraceRecord = {
            "schema": CANONICAL_TRACE_SCHEMA,
            "schema_version": CANONICAL_TRACE_VERSION,
            "run_id": self.run_id,
            "backend": self.backend,
            "backend_version": self.backend_version,
            "seed": self.seed,
            "event_id": self._event_id,
            "time_us": int(time_us),
            "event": str(event),
            **self.context,
            **{key: value for key, value in fields.items() if value is not None},
        }
        self._event_id += 1
        if self.sink is not None:
            self.sink(record)
        return record


def trace_sha256(records: Iterable[Mapping[str, object]]) -> str:
    digest = hashlib.sha256()
    for record in records:
        digest.update(canonical_json_line(record).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def write_trace_jsonl(path: str | Path, records: Iterable[Mapping[str, object]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(canonical_json_line(record))
            stream.write("\n")


__all__ = [
    "CANONICAL_TRACE_SCHEMA",
    "CANONICAL_TRACE_VERSION",
    "CanonicalTraceEmitter",
    "TraceRecord",
    "TraceSink",
    "canonical_json_line",
    "trace_sha256",
    "write_trace_jsonl",
]
