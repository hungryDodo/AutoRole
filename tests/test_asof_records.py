"""Synthetic contract tests for the pure as-of record utility."""
import pytest

from autorole.data.asof_records import Record, SnapshotEntry, asof_snapshot, latest_by_source


def _row(source, event, available, revision, status="valid", payload=(1,)):
    return Record(source, event, available, revision, status, payload)


def test_cutoff_is_inclusive_and_ages_keep_event_and_arrival_clocks_separate():
    snapshot = asof_snapshot((_row("a", 4, 7, 0, payload=(2,)),), 7)
    assert len(snapshot) == 1
    entry = snapshot[0]
    assert (entry.source_id, entry.event_end_tick, entry.available_tick, entry.cutoff_tick) == ("a", 4, 7, 7)
    assert (entry.event_age_ticks, entry.arrival_age_ticks, entry.payload) == (3, 0, (2,))
    assert isinstance(snapshot, tuple)


def test_future_records_and_future_conflicts_cannot_change_an_earlier_snapshot():
    early = _row("a", 2, 3, 0, payload=(5,))
    future_invalid = Record("a", 2, 9, "not-a-revision", "not-a-status", [99])
    before = asof_snapshot((early, future_invalid), 4)
    assert [(item.revision, item.payload) for item in before] == [(0, (5,))]
    with pytest.raises(ValueError):
        asof_snapshot((early, future_invalid), 9)
    assert [(item.revision, item.payload) for item in before] == [(0, (5,))]


def test_reordering_and_duplicate_delivery_are_idempotent_with_earliest_visible_arrival():
    first = _row("a", 2, 5, 1, payload=(3,))
    duplicate = _row("a", 2, 7, 1, payload=(3,))
    other = _row("b", 1, 4, 0, payload=(8,))
    left = asof_snapshot((duplicate, other, first), 7)
    right = asof_snapshot((first, duplicate, other), 7)
    assert left == right
    assert [(item.source_id, item.available_tick) for item in left] == [("a", 5), ("b", 4)]


def test_visible_same_revision_conflict_fails_but_future_conflict_does_not():
    old = _row("a", 2, 2, 0, payload=(1,))
    conflict = _row("a", 2, 3, 0, payload=(2,))
    assert asof_snapshot((old, conflict), 2)[0].payload == (1,)
    with pytest.raises(ValueError):
        asof_snapshot((old, conflict), 3)


def test_withdrawal_supersedes_visible_valid_version_without_resurrection():
    valid = _row("a", 5, 5, 0, payload=(4,))
    withdrawn = _row("a", 5, 7, 1, "withdrawn", None)
    before, after = asof_snapshot((valid, withdrawn), 6), asof_snapshot((valid, withdrawn), 7)
    assert before[0].status == "valid" and before[0].payload == (4,)
    assert after[0].status == "withdrawn" and after[0].payload is None


def test_latest_by_source_uses_latest_event_not_arrival_or_cross_event_revision():
    records = (
        _row("a", 10, 10, 0, payload=(1,)),
        _row("a", 8, 20, 9, payload=(9,)),
        _row("b", 3, 3, 0, "withdrawn", None),
    )
    latest = latest_by_source(asof_snapshot(records, 20))
    assert [(item.source_id, item.event_end_tick, item.status) for item in latest] == [
        ("a", 10, "valid"), ("b", 3, "withdrawn")
    ]


def test_missing_and_pre_end_availability_are_explicit_errors_before_source_semantics():
    with pytest.raises(ValueError):
        asof_snapshot((Record("a", 1, None, "bad", "bad", [1]),), 1)
    with pytest.raises(ValueError):
        asof_snapshot((_row("a", 4, 3, 0),), 4)


@pytest.mark.parametrize(
    "record",
    (
        Record("a", True, 1, 0, "valid", (1,)),
        Record("a", 1, 1.0, 0, "valid", (1,)),
        Record("a", 1, 1, -1, "valid", (1,)),
        Record("a", 1, 1, 0, "valid", (True,)),
        Record("a", 1, 1, 0, "withdrawn", (1,)),
    ),
)
def test_visible_record_fields_are_strict_and_sourcefree(record):
    with pytest.raises(ValueError):
        asof_snapshot((record,), 1)


def test_latest_by_source_rejects_merged_pre_and_post_withdrawal_snapshots():
    valid = _row("a", 5, 5, 0, payload=(4,))
    withdrawn = _row("a", 5, 7, 1, "withdrawn", None)
    before = asof_snapshot((valid, withdrawn), 6)
    after = asof_snapshot((valid, withdrawn), 7)
    with pytest.raises(ValueError):
        latest_by_source(before + after)
    with pytest.raises(ValueError):
        latest_by_source(after + before)
    assert latest_by_source(after)[0].status == "withdrawn"


def test_latest_by_source_requires_one_cutoff_and_one_entry_per_event_identity():
    first = SnapshotEntry("a", 2, 2, 0, "valid", (1,), 4)
    duplicate = SnapshotEntry("a", 2, 3, 1, "valid", (2,), 4)
    mixed_cutoff = SnapshotEntry("b", 3, 3, 0, "valid", (3,), 5)
    with pytest.raises(ValueError):
        latest_by_source((first, duplicate))
    with pytest.raises(ValueError):
        latest_by_source((first, mixed_cutoff))


@pytest.mark.parametrize(
    "entry",
    (
        SnapshotEntry("a", 3, 2, 0, "valid", (1,), 3),
        SnapshotEntry("a", 1, 1, 0, "valid", [1], 3),
        SnapshotEntry("a", 1, 1, 0, object(), (1,), 3),
    ),
)
def test_latest_by_source_revalidates_manually_constructed_snapshot_entries(entry):
    with pytest.raises(ValueError):
        latest_by_source((entry,))
