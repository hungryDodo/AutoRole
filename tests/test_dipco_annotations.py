import numpy as np
import pytest

from autorole.data.dipco_annotations import prepare_reference_intervals


def row(speaker, start, end, **extra):
    return {"speaker": speaker, "start": start, "end": end,
            **{node:{'start':start,'end':end} for node in ('U01','U02','U03')},**extra}


def test_half_open_endpoints_and_subsample_close_ticks():
    result = prepare_reference_intervals([
        row("P05", "00:00:00", "00:00:01"),
        row("P06", "00:00:00.999937", "00:00:01.000001"),
    ], seconds=2)
    assert result["reference_count"].tolist() == [2, 0]
    assert result["target_ids"].tolist() == [2, 0]


def test_same_speaker_overlaps_and_adjacency_union_before_distinct_count():
    result = prepare_reference_intervals([
        row("P05", "00:00:00", "00:00:01"), row("P05", "00:00:01", "00:00:02"),
        row("P05", "00:00:00.5", "00:00:01.5"), row("P06", "00:00:00", "00:00:01"),
    ], seconds=2)
    assert result["reference_count"].tolist() == [2, 1]
    assert result["metadata"]["union_rows"] == 2


def test_all_tagged_rows_count_and_clock_offsets_are_reported_not_corrected():
    result = prepare_reference_intervals([
        row("P05", "00:00:00", "00:00:01", words="ignored", noise="yes", laugh=True,
            unintelligible=True, U01_start="00:00:00.200000", U01_end="00:00:01.100000"),
    ], seconds=2)
    assert result["reference_count"].tolist() == [1, 0]
    assert result["metadata"]["max_abs_node_delta_half_microseconds"] == 400_000
    assert result["metadata"]["all_provided_utterance_rows_included_regardless_of_tags"] is True


def test_malformed_time_and_disallowed_prefix_pid_fail():
    with pytest.raises(ValueError, match="timestamp"):
        prepare_reference_intervals([row("P05", "00:00:00.1234567", "00:00:01")])
    with pytest.raises(ValueError, match="disallowed"):
        prepare_reference_intervals([row("P99", "00:00:00", "00:00:01")])


def test_fixed_ticks_have_no_annotation_mask():
    result = prepare_reference_intervals([], seconds=3)
    assert result["reference_count"].dtype == np.int16
    assert result["target_ids"].dtype == np.int16
    assert result["reference_count"].tolist() == [0, 0, 0]
    assert "mask" not in result


@pytest.mark.parametrize('replacement',[None,{'start':'00:00:00','end':None},{'start':'00:00:02','end':'00:00:01'}])
def test_missing_partial_or_reversed_node_endpoints_cannot_appear_as_zero_delta(replacement):
    record=row('P05','00:00:00','00:00:01',U02=replacement)
    with pytest.raises(ValueError,match='node'):
        prepare_reference_intervals([record])
