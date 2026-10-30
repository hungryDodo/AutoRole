"""Pure, source-free snapshots in one caller-supplied comparable tick domain.

Actor availability and revision provenance are caller assertions, not facts proven here.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Record:
    """One delivered copy; semantic fields are checked only once it is visible."""

    source_id: object
    event_end_tick: object
    available_tick: object
    revision: object
    status: object
    payload: object


@dataclass(frozen=True)
class SnapshotEntry:
    """The selected visible revision for one source/event at one cutoff."""

    source_id: str
    event_end_tick: int
    available_tick: int
    revision: int
    status: str
    payload: tuple[int, ...] | None
    cutoff_tick: int

    @property
    def event_age_ticks(self) -> int:
        return self.cutoff_tick - self.event_end_tick

    @property
    def arrival_age_ticks(self) -> int:
        return self.cutoff_tick - self.available_tick


def _tick(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer tick")
    return value


def _fields(source_id: object, event_end: object, available: object, revision: object,
            status: object, payload: object, cutoff: object) -> tuple[str, int, int, int, str, tuple[int, ...] | None]:
    cutoff_tick = _tick(cutoff, "cutoff_tick")
    if not isinstance(source_id, str) or not source_id:
        raise ValueError("source_id must be a nonempty string")
    event_end_tick = _tick(event_end, "event_end_tick")
    available_tick = _tick(available, "available_tick")
    if available_tick < event_end_tick:
        raise ValueError("available_tick cannot precede event_end_tick")
    if available_tick > cutoff_tick:
        raise ValueError("available_tick cannot exceed cutoff_tick")
    revision_tick = _tick(revision, "revision")
    if not isinstance(status, str) or status not in ("valid", "withdrawn"):
        raise ValueError("status must be valid or withdrawn")
    if status == "withdrawn":
        if payload is not None:
            raise ValueError("withdrawn records require a None payload")
        normalized_payload = None
    else:
        if not isinstance(payload, tuple) or any(
            isinstance(value, bool) or not isinstance(value, int) for value in payload
        ):
            raise ValueError("valid payload must be an immutable tuple of integers")
        normalized_payload = payload
    return source_id, event_end_tick, available_tick, revision_tick, status, normalized_payload


def asof_snapshot(records: object, cutoff_tick: object) -> tuple[SnapshotEntry, ...]:
    """Select each event's highest revision available at the inclusive cutoff."""

    cutoff = _tick(cutoff_tick, "cutoff_tick")
    try:
        iterator = iter(records)
    except TypeError as error:
        raise ValueError("records must be iterable") from error
    versions: dict[tuple[str, int, int], tuple[int, str, tuple[int, ...] | None]] = {}
    for record in iterator:
        if not isinstance(record, Record):
            raise ValueError("records must be Record instances")
        available = _tick(record.available_tick, "available_tick")
        if available > cutoff:
            continue
        source, event_end, available, revision, status, payload = _fields(
            record.source_id, record.event_end_tick, available, record.revision, record.status, record.payload, cutoff
        )
        version_key = (source, event_end, revision)
        content = (available, status, payload)
        old = versions.get(version_key)
        if old is None:
            versions[version_key] = content
        else:
            old_available, old_status, old_payload = old
            if (old_status, old_payload) != (status, payload):
                raise ValueError("conflicting visible copies of one event revision")
            if available < old_available:
                versions[version_key] = content
    selected: dict[tuple[str, int], tuple[int, int, str, tuple[int, ...] | None]] = {}
    for (source, event_end, revision), (available, status, payload) in versions.items():
        event_key = (source, event_end)
        old = selected.get(event_key)
        if old is None or revision > old[0]:
            selected[event_key] = (revision, available, status, payload)
    return tuple(
        SnapshotEntry(source, event_end, available, revision, status, payload, cutoff)
        for (source, event_end), (revision, available, status, payload) in sorted(selected.items())
    )


def latest_by_source(snapshot: object) -> tuple[SnapshotEntry, ...]:
    """Return latest events from one canonical as-of snapshot, including withdrawals."""

    if not isinstance(snapshot, tuple) or any(not isinstance(entry, SnapshotEntry) for entry in snapshot):
        raise ValueError("snapshot must be a tuple of SnapshotEntry values")
    cutoff: int | None = None
    identities: set[tuple[str, int]] = set()
    latest: dict[str, SnapshotEntry] = {}
    for entry in snapshot:
        entry_cutoff = _tick(entry.cutoff_tick, "cutoff_tick")
        if cutoff is None:
            cutoff = entry_cutoff
        elif entry_cutoff != cutoff:
            raise ValueError("snapshot entries must share one cutoff_tick")
        source, event_end, available, revision, status, payload = _fields(
            entry.source_id, entry.event_end_tick, entry.available_tick, entry.revision,
            entry.status, entry.payload, entry_cutoff
        )
        identity = (source, event_end)
        if identity in identities:
            raise ValueError("snapshot has duplicate source/event identities")
        identities.add(identity)
        old = latest.get(entry.source_id)
        if old is None or event_end > old.event_end_tick:
            latest[entry.source_id] = entry
    return tuple(latest[source] for source in sorted(latest))
