"""Attack-oriented tests for the pure Indoor/Intel prepared-v2 engine."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pytest

from autorole.data.n1_anchor_manifests import INTEL_EDGE_ROSTER_SHA256
from autorole.data.n1_indoor_prepared_v2 import (
    HEADER_LINE_BYTES_SHA256,
    RAW_RELATIVE_PATH,
    IndoorMetadataRow,
    build_indoor_preparation_plan,
)
from autorole.data.n1_intel_prepared_v2 import (
    MAXIMUM_GAP_US,
    IntelMetadataRow,
    build_intel_preparation_plan,
)
from autorole.data.n1_prepared_v2 import (
    CONTRACT_ID,
    GroupPlan,
    SPLIT_SEED,
    canonical_sha256,
    split_for_group,
    validate_preparation_plan,
)
from autorole.data.n1_prepared_v2_materialization import materialize_observable
from autorole.data.n1_prepared_v2_validation import validate_observable_prepared_v2


def _acquisition_for(split: str, ordinal: int) -> str:
    for candidate in range(10_000):
        acquisition = f"acq-{split}-{candidate}"
        group_id = f"{RAW_RELATIVE_PATH}\x1f{acquisition}\x1f{ordinal}"
        if split_for_group(group_id) == split:
            return acquisition
    raise AssertionError("failed to construct deterministic split fixture")


def _indoor_rows() -> tuple[IndoorMetadataRow, ...]:
    rows: list[IndoorMetadataRow] = []
    timestamp = 1_000_000
    for ordinal, split in enumerate(("train", "val", "test")):
        acquisition = _acquisition_for(split, ordinal)
        for step in range(32):
            # Sensor B is intentionally absent at train step 3 to exercise zero+mask.
            nodes = ("A",) if split == "train" and step == 3 else ("A", "B")
            for node in nodes:
                rows.append(IndoorMetadataRow(
                    f"i-{ordinal}-{step}-{node}", timestamp, acquisition, node,
                ))
            timestamp += 10_000_000
    return tuple(rows)


class RecordingReader:
    def __init__(self, rows: tuple[object, ...], channels: int, *, poison_test: bool = True) -> None:
        self.channels = channels
        self.calls: list[tuple[str, str, str]] = []
        self.values = {
            getattr(row, "row_id"): tuple(float(index + channel + 1) for channel in range(channels))
            for index, row in enumerate(rows)
        }
        self.labels = {getattr(row, "row_id"): index % 2 for index, row in enumerate(rows)}
        self.poison_test = poison_test

    def read_values(self, row_id: str, *, split: str, purpose: str) -> tuple[float, ...]:
        if split == "test" and self.poison_test:
            raise AssertionError("sealed test value was accessed")
        self.calls.append((row_id, split, purpose))
        return self.values[row_id]

    def read_label(self, row_id: str, *, split: str, purpose: str) -> object:
        if split == "test" and self.poison_test:
            raise AssertionError("sealed test label was accessed")
        self.calls.append((row_id, split, purpose))
        return self.labels[row_id]


def test_indoor_metadata_plan_is_outcome_free_exact_and_deterministic() -> None:
    rows = _indoor_rows()
    first = build_indoor_preparation_plan(
        rows, header_line_sha256=HEADER_LINE_BYTES_SHA256,
    )
    second = build_indoor_preparation_plan(
        rows, header_line_sha256=HEADER_LINE_BYTES_SHA256,
    )
    assert first == second
    assert [group.split for group in first.groups] == ["train", "val", "test"]
    assert all(group.window_starts == (0,) for group in first.groups)
    assert first.node_ids == ("A", "B")
    assert len(first.graph_manifest["edges"]) == 1
    assert first.graph_manifest["dynamic_neighbors"] is False
    assert first.plan_manifest["contract_id"] == CONTRACT_ID
    assert first.plan_manifest["split_seed"] == SPLIT_SEED
    assert validate_preparation_plan(first) is first


def test_indoor_labels_are_attached_only_after_split_and_cannot_group() -> None:
    rows = _indoor_rows()
    plan = build_indoor_preparation_plan(rows, header_line_sha256=HEADER_LINE_BYTES_SHA256)
    reader_a = RecordingReader(rows, 5)
    reader_b = RecordingReader(rows, 5)
    reader_b.labels = {row_id: 1 - value for row_id, value in reader_b.labels.items()}
    a = materialize_observable(plan, reader_a)
    b = materialize_observable(plan, reader_b)
    assert a.plan.plan_manifest == b.plan.plan_manifest
    assert [group.group_id for group in a.groups] == [group.group_id for group in b.groups]
    assert a.normalization_manifest == b.normalization_manifest
    assert a.diagnostics_manifest == b.diagnostics_manifest
    assert a.artifact_manifest["manifest_sha256"] != b.artifact_manifest["manifest_sha256"]

    @dataclass(frozen=True)
    class OutcomeBearingRow:
        row_id: str
        timestamp_us: int
        acquisition_id: str
        node_id: str
        scenario_label: str

    bad = OutcomeBearingRow("bad", 1, "a", "A", "fire")
    with pytest.raises(ValueError, match="only IndoorMetadataRow"):
        build_indoor_preparation_plan(
            (bad,),  # type: ignore[arg-type]
            header_line_sha256=HEADER_LINE_BYTES_SHA256,
        )


def test_indoor_test_poison_zero_mask_train_only_norm_and_complete_hashes() -> None:
    rows = _indoor_rows()
    plan = build_indoor_preparation_plan(rows, header_line_sha256=HEADER_LINE_BYTES_SHA256)
    reader = RecordingReader(rows, 5)
    bundle = materialize_observable(plan, reader)
    poison = RecordingReader(rows, 5)
    for group in plan.groups:
        if group.split == "test":
            for row in group.rows:
                poison.values[row.row_id] = (float("nan"),) * 5
                poison.labels[row.row_id] = float("nan")
    repeated = materialize_observable(plan, poison)
    assert {group.split for group in bundle.groups} == {"train", "val"}
    assert all(record.split != "test" for record in bundle.access_log)
    assert all(split != "test" for _, split, _ in reader.calls)
    assert bundle.diagnostics_manifest["test_values_accessed"] is False
    assert bundle.diagnostics_manifest["test_labels_accessed"] is False
    assert len(bundle.artifact_manifest["test_membership_group_ids"]) == 1
    train = next(group for group in bundle.groups if group.split == "train")
    assert train.mask[3, 1].tolist() == [0, 0, 0, 0, 0]
    assert train.values[3, 1].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]
    assert train.labels is not None and train.labels[3][1] is None
    assert train.values.flags.writeable is False and train.mask.flags.writeable is False
    with pytest.raises(ValueError):
        train.values.setflags(write=True)
    assert set(bundle.diagnostics_manifest["splits"]) == {"train", "val"}
    assert repeated.artifact_manifest == bundle.artifact_manifest
    assert validate_observable_prepared_v2(bundle) is bundle


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda rows: rows[:1] + (replace(rows[1], timestamp_us=True),) + rows[2:], "non-boolean"),
        (lambda rows: rows[:1] + (replace(rows[1], acquisition_id="bad\x1fgroup"),) + rows[2:], "separator"),
        (lambda rows: rows[:1] + (replace(rows[1], row_id=rows[0].row_id),) + rows[2:], "row IDs"),
        (lambda rows: rows[:1] + (replace(rows[1], node_id=rows[0].node_id),) + rows[2:], "nodes at one timestamp"),
        (lambda rows: (rows[1], rows[0]) + rows[2:], "nodes at one timestamp"),
    ],
)
def test_indoor_metadata_attacks_fail_closed(mutate: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build_indoor_preparation_plan(
            mutate(_indoor_rows()), header_line_sha256=HEADER_LINE_BYTES_SHA256,
        )
    with pytest.raises(ValueError, match="header line identity"):
        build_indoor_preparation_plan(_indoor_rows(), header_line_sha256="0" * 64)


@pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), 1e100])
def test_payload_bool_and_nonfinite_attacks_fail_closed(bad: object) -> None:
    rows = _indoor_rows()
    plan = build_indoor_preparation_plan(rows, header_line_sha256=HEADER_LINE_BYTES_SHA256)
    reader = RecordingReader(rows, 5)
    first_train = plan.groups[0].rows[0].row_id
    reader.values[first_train] = (bad, 2.0, 3.0, 4.0, 5.0)  # type: ignore[assignment]
    with pytest.raises(ValueError, match="non-boolean|finite"):
        materialize_observable(plan, reader)


def _intel_rows(*, segments: int = 3, tail: int = 1) -> tuple[IntelMetadataRow, ...]:
    rows: list[IntelMetadataRow] = []
    epoch_number = 1
    timestamp = 1_000_000
    for segment in range(segments):
        if segment:
            timestamp += MAXIMUM_GAP_US + 1
        for offset in range(512 + tail):
            motes = (2, 1) if offset == 0 else (1,)
            for mote in motes:  # Reverse first-epoch order must be canonicalized, not rejected.
                rows.append(IntelMetadataRow(
                    f"x-{segment}-{offset}-{mote}", epoch_number, timestamp, mote,
                ))
            epoch_number += 1
            timestamp += 1_000_000
    return tuple(rows)


def test_intel_epoch_first_blocks_tails_windows_and_official_graph() -> None:
    rows = _intel_rows()
    plan = build_intel_preparation_plan(rows)
    assert [group.split for group in plan.groups] == ["train", "val", "test"]
    assert plan.dropped_tail_step_count == 3
    assert [len(group.timestamps_us) for group in plan.groups] == [512, 512, 512]
    assert all(len(group.window_starts) == 29 for group in plan.groups)
    assert [row.node_index for row in plan.groups[0].rows[:2]] == [0, 1]
    assert len(plan.graph_manifest["edges"]) == 216
    assert plan.graph_manifest["edge_roster_sha256"] == INTEL_EDGE_ROSTER_SHA256
    assert plan.graph_manifest["directed"] is True
    assert validate_preparation_plan(plan) is plan

    # Raw row order is ignored after global integer-epoch grouping; first-seen
    # distinct epoch order remains increasing and motes canonicalize ascending.
    small = list(_intel_rows(segments=1, tail=0))
    moved = small.pop(1)
    small.insert(3, moved)
    interleaved = build_intel_preparation_plan(tuple(small))
    assert [row.node_index for row in interleaved.groups[0].rows[:2]] == [0, 1]

    gapped = tuple(
        IntelMetadataRow(f"gap-{index}", (index + 1) * 2, (index + 1) * 1_000_000, 1)
        for index in range(1024)
    )
    gapped_plan = build_intel_preparation_plan(gapped)
    assert len(gapped_plan.groups) == 2
    assert gapped_plan.groups[1].step_ids is not None
    assert gapped_plan.groups[1].step_ids[0] == 1026
    assert validate_preparation_plan(gapped_plan) is gapped_plan

    duplicate_gap = list(gapped)
    duplicate_gap[700] = replace(
        duplicate_gap[700], epoch=duplicate_gap[699].epoch,
        timestamp_us=duplicate_gap[699].timestamp_us,
    )
    with pytest.raises(ValueError, match="duplicate Intel epoch/mote"):
        build_intel_preparation_plan(tuple(duplicate_gap))
    reversed_gap = list(gapped)
    reversed_gap[700] = replace(reversed_gap[700], epoch=1)
    with pytest.raises(ValueError, match="strictly increasing"):
        build_intel_preparation_plan(tuple(reversed_gap))
    negative_gap = list(gapped)
    negative_gap[0] = replace(negative_gap[0], epoch=-2)
    with pytest.raises(ValueError, match="non-boolean integer"):
        build_intel_preparation_plan(tuple(negative_gap))


def test_intel_observable_materialization_never_reads_test_or_labels() -> None:
    rows = _intel_rows()
    plan = build_intel_preparation_plan(rows)
    reader = RecordingReader(rows, 4)

    def forbidden_label(*args: object, **kwargs: object) -> object:
        raise AssertionError("Intel has no label access")

    reader.read_label = forbidden_label  # type: ignore[method-assign]
    bundle = materialize_observable(plan, reader)
    assert all(kind.kind == "values" for kind in bundle.access_log)
    assert all(split != "test" for _, split, _ in reader.calls)
    assert all(group.labels is None for group in bundle.groups)
    assert validate_observable_prepared_v2(bundle) is bundle
    repeated = materialize_observable(plan, RecordingReader(rows, 4))
    assert repeated.artifact_manifest == bundle.artifact_manifest


def test_intel_duplicate_timestamp_epoch_tail_header_and_bool_attacks() -> None:
    rows = _intel_rows(segments=1, tail=0)
    duplicate = rows[:2] + (replace(rows[1], row_id="duplicate"),) + rows[2:]
    with pytest.raises(ValueError, match="duplicate Intel epoch/mote"):
        build_intel_preparation_plan(duplicate)
    inconsistent = rows[:1] + (replace(rows[1], timestamp_us=rows[1].timestamp_us + 1),) + rows[2:]
    with pytest.raises(ValueError, match="one exact timestamp"):
        build_intel_preparation_plan(inconsistent)
    reversed_epoch = rows[:2] + (replace(rows[2], epoch=0),) + rows[3:]
    with pytest.raises(ValueError, match="strictly increasing"):
        build_intel_preparation_plan(reversed_epoch)
    with pytest.raises(ValueError, match="non-boolean"):
        build_intel_preparation_plan((replace(rows[0], epoch=True),) + rows[1:])
    with pytest.raises(ValueError, match="headerless"):
        build_intel_preparation_plan(rows, header_line_bytes=b"invented")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="complete 512"):
        build_intel_preparation_plan(rows[:100])

    plan = build_intel_preparation_plan(rows)
    negative = replace(plan.groups[0], step_ids=tuple(value - 1000 for value in plan.groups[0].step_ids or ()))
    from autorole.data.n1_prepared_v2 import seal_plan

    with pytest.raises(ValueError, match="Intel epoch ID"):
        seal_plan(
            dataset_id=plan.dataset_id, channel_count=plan.channel_count,
            node_ids=plan.node_ids, groups=(negative,), graph_manifest=plan.graph_manifest,
            source_structure=plan.source_structure,
        )


def test_graph_and_manifest_tampering_fail_even_when_self_resigned() -> None:
    plan = build_indoor_preparation_plan(
        _indoor_rows(), header_line_sha256=HEADER_LINE_BYTES_SHA256,
    )
    graph = dict(plan.graph_manifest)
    graph["edges"] = []
    graph["edge_roster_sha256"] = canonical_sha256({"edges": []})
    graph["manifest_sha256"] = canonical_sha256(
        {key: value for key, value in graph.items() if key != "manifest_sha256"}
    )
    changed = replace(plan, graph_manifest=graph)
    payload = dict(changed.plan_manifest)
    payload["graph_manifest"] = graph
    payload["plan_sha256"] = canonical_sha256(
        {key: value for key, value in payload.items() if key != "plan_sha256"}
    )
    changed = replace(changed, plan_manifest=payload)
    with pytest.raises(ValueError, match="graph manifest"):
        validate_preparation_plan(changed)

    source = dict(plan.source_structure)
    source["metadata_row_count"] -= 1
    changed = replace(plan, source_structure=source)
    payload = dict(changed.plan_manifest)
    payload["source_structure"] = source
    payload["plan_sha256"] = canonical_sha256(
        {key: value for key, value in payload.items() if key != "plan_sha256"}
    )
    with pytest.raises(ValueError, match="source structure"):
        validate_preparation_plan(replace(changed, plan_manifest=payload))


@pytest.mark.parametrize("node_ids", [(True, 2), (1, 2), (float("nan"), "A"), ("", "A"), ("e\u0301", "x")])
def test_public_indoor_graph_rejects_non_text_non_nfc_rosters(node_ids: tuple[object, ...]) -> None:
    from autorole.data.n1_prepared_v2 import build_graph_manifest

    with pytest.raises(ValueError):
        build_graph_manifest("indoor_fire", node_ids)  # type: ignore[arg-type]


def test_resigned_plan_rejects_negative_reversed_boundary_and_empty_timestep() -> None:
    plan = build_indoor_preparation_plan(
        _indoor_rows(), header_line_sha256=HEADER_LINE_BYTES_SHA256,
    )

    def reseal(groups: tuple[GroupPlan, ...], source: dict[str, object] | None = None) -> object:
        from autorole.data.n1_prepared_v2 import seal_plan

        return seal_plan(
            dataset_id=plan.dataset_id, channel_count=plan.channel_count,
            node_ids=plan.node_ids, groups=groups, graph_manifest=plan.graph_manifest,
            source_structure=source or dict(plan.source_structure),
        )

    negative = replace(plan.groups[0], timestamps_us=(-1,) + plan.groups[0].timestamps_us[1:])
    with pytest.raises(ValueError, match="non-boolean integer"):
        reseal((negative,) + plan.groups[1:])

    overlap_times = tuple(
        plan.groups[0].timestamps_us[0] + index * 10_000_000
        for index in range(len(plan.groups[1].timestamps_us))
    )
    overlap = replace(plan.groups[1], timestamps_us=overlap_times)
    with pytest.raises(ValueError, match="boundary"):
        reseal((plan.groups[0], overlap) + plan.groups[2:])

    removed = tuple(row for row in plan.groups[0].rows if row.time_index != 3)
    empty_time = replace(plan.groups[0], rows=removed)
    source = dict(plan.source_structure)
    source["metadata_row_count"] = int(source["metadata_row_count"]) - 1
    with pytest.raises(ValueError, match="every retained"):
        reseal((empty_time,) + plan.groups[1:], source)


def test_intel_tail_identity_contract_and_loader_are_recomputed(monkeypatch: pytest.MonkeyPatch) -> None:
    from autorole.data import n1_prepared_v2 as engine

    plan = build_intel_preparation_plan(_intel_rows(segments=1, tail=1))
    source = dict(plan.source_structure)
    source["dropped_tail_metadata_sha256"] = "0" * 64
    from autorole.data.n1_prepared_v2 import seal_plan

    with pytest.raises(ValueError, match="source structure"):
        seal_plan(
            dataset_id=plan.dataset_id, channel_count=plan.channel_count,
            node_ids=plan.node_ids, groups=plan.groups, graph_manifest=plan.graph_manifest,
            source_structure=source, dropped_tail_step_count=plan.dropped_tail_step_count,
            dropped_tail_metadata=plan.dropped_tail_metadata,
        )

    def rejected_contract() -> object:
        raise ValueError("contract drift sentinel")

    monkeypatch.setattr(engine._frozen_contract, "load_contract", rejected_contract)
    with pytest.raises(ValueError, match="contract drift sentinel"):
        validate_preparation_plan(plan)
    with pytest.raises(ValueError, match="contract drift sentinel"):
        materialize_observable(plan, RecordingReader(_intel_rows(segments=1, tail=1), 4))


def test_intel_per_segment_row_count_cannot_be_shifted_and_resigned() -> None:
    from autorole.data.n1_prepared_v2 import seal_plan

    plan = build_intel_preparation_plan(_intel_rows(segments=2, tail=0))
    assert plan.source_structure["segment_metadata_row_counts"] == [513, 513]
    source = dict(plan.source_structure)
    source["segment_metadata_row_counts"] = [514, 512]
    with pytest.raises(ValueError, match="per-segment metadata row count"):
        seal_plan(
            dataset_id=plan.dataset_id, channel_count=plan.channel_count,
            node_ids=plan.node_ids, groups=plan.groups, graph_manifest=plan.graph_manifest,
            source_structure=source, dropped_tail_step_count=plan.dropped_tail_step_count,
            dropped_tail_metadata=plan.dropped_tail_metadata,
        )


@pytest.mark.parametrize("segment_lengths", [(512,), (513,), (1024,), (512, 513), (1025, 514)])
def test_intel_segment_partition_conserves_epochs_rows_blocks_and_tails(
    segment_lengths: tuple[int, ...],
) -> None:
    rows: list[IntelMetadataRow] = []
    epoch = 1
    timestamp = 1_000_000
    expected_rows: list[int] = []
    for segment, length in enumerate(segment_lengths):
        if segment:
            timestamp += MAXIMUM_GAP_US + 1
        row_count = 0
        for offset in range(length):
            motes = (1, 2) if offset % 97 == 0 else (1,)
            for mote in motes:
                rows.append(IntelMetadataRow(f"p-{segment}-{offset}-{mote}", epoch, timestamp, mote))
                row_count += 1
            epoch += 1
            timestamp += 1_000_000
        expected_rows.append(row_count)
    plan = build_intel_preparation_plan(tuple(rows))
    assert plan.source_structure["segment_distinct_epoch_counts"] == list(segment_lengths)
    assert plan.source_structure["segment_metadata_row_counts"] == expected_rows
    assert len(plan.groups) == sum(length // 512 for length in segment_lengths)
    assert plan.dropped_tail_step_count == sum(length % 512 for length in segment_lengths)
    assert validate_preparation_plan(plan) is plan


def test_artifact_emitted_split_roster_is_derived_not_hardcoded() -> None:
    from autorole.data.n1_prepared_v2 import seal_plan

    rows = _indoor_rows()
    full = build_indoor_preparation_plan(rows, header_line_sha256=HEADER_LINE_BYTES_SHA256)
    train = full.groups[0]
    source = dict(full.source_structure)
    source["metadata_row_count"] = len(train.rows)
    plan = seal_plan(
        dataset_id=full.dataset_id, channel_count=full.channel_count,
        node_ids=full.node_ids, groups=(train,), graph_manifest=full.graph_manifest,
        source_structure=source,
    )
    bundle = materialize_observable(plan, RecordingReader(rows, 5))
    assert bundle.artifact_manifest["emitted_payload_splits"] == ["train"]
    assert validate_observable_prepared_v2(bundle) is bundle


def test_observable_artifact_access_or_normalization_self_resign_fails() -> None:
    rows = _indoor_rows()
    plan = build_indoor_preparation_plan(rows, header_line_sha256=HEADER_LINE_BYTES_SHA256)
    bundle = materialize_observable(plan, RecordingReader(rows, 5))
    access = bundle.access_log + (replace(bundle.access_log[0], split="test"),)
    artifact = dict(bundle.artifact_manifest)
    artifact["access_log_sha256"] = canonical_sha256([record.__dict__ for record in access])
    artifact["manifest_sha256"] = canonical_sha256(
        {key: value for key, value in artifact.items() if key != "manifest_sha256"}
    )
    with pytest.raises(ValueError, match="access log"):
        validate_observable_prepared_v2(replace(bundle, access_log=access, artifact_manifest=artifact))

    normalization = dict(bundle.normalization_manifest)
    normalization["center"] = [value + 1.0 for value in normalization["center"]]
    normalization["manifest_sha256"] = canonical_sha256(
        {key: value for key, value in normalization.items() if key != "manifest_sha256"}
    )
    artifact = dict(bundle.artifact_manifest)
    artifact["normalization_manifest_sha256"] = normalization["manifest_sha256"]
    artifact["manifest_sha256"] = canonical_sha256(
        {key: value for key, value in artifact.items() if key != "manifest_sha256"}
    )
    with pytest.raises(ValueError, match="does not recompute"):
        validate_observable_prepared_v2(
            replace(bundle, normalization_manifest=normalization, artifact_manifest=artifact)
        )


@pytest.mark.parametrize("bad_label", [True, float("nan"), float("inf")])
def test_observable_label_domain_self_resign_fails(bad_label: object) -> None:
    rows = _indoor_rows()
    plan = build_indoor_preparation_plan(rows, header_line_sha256=HEADER_LINE_BYTES_SHA256)
    bundle = materialize_observable(plan, RecordingReader(rows, 5))
    group = bundle.groups[0]
    labels = [list(row) for row in group.labels or ()]
    labels[0][0] = bad_label
    changed_group = replace(group, labels=tuple(tuple(row) for row in labels))
    groups = (changed_group,) + bundle.groups[1:]
    artifact = dict(bundle.artifact_manifest)
    manifests = [dict(item) for item in artifact["groups"]]
    manifests[0]["labels_sha256"] = canonical_sha256(changed_group.labels)
    manifests[0]["manifest_sha256"] = canonical_sha256(
        {key: value for key, value in manifests[0].items() if key != "manifest_sha256"}
    )
    artifact["groups"] = manifests
    artifact["manifest_sha256"] = canonical_sha256(
        {key: value for key, value in artifact.items() if key != "manifest_sha256"}
    )
    with pytest.raises(ValueError, match="non-boolean|finite"):
        validate_observable_prepared_v2(replace(bundle, groups=groups, artifact_manifest=artifact))
