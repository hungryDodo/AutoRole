import numpy as np

from autorole.data.activity_diagnostics import nearest_support, occupancy_diagnostics


def _row(speaker, start, end):
    return {"speaker": speaker, "start": start, "end": end, "tags": ["ALL"]}


def test_changing_mask_observes_returned_target_and_close_boundary():
    records = [_row("P1", "00:00:00", "00:00:02"), _row("P2", "00:00:00.200000", "00:00:00.400000"),
               _row("P2", "00:00:00.600000", "00:00:00.800000"), _row("P3", "00:00:00.250000", "00:00:00.750000")]
    result = occupancy_diagnostics(records, speakers=("P1", "P2", "P3"), seconds=2)
    assert result["target_ids"][0] == 1 and result["changing_window_mask"][0]
    boundary = occupancy_diagnostics([_row("P1", "00:00:01", "00:00:02")], speakers=("P1",), seconds=2)
    assert not boundary["changing_window_mask"].any()
    close = occupancy_diagnostics([_row("P1", "00:00:00.999937", "00:00:02")], speakers=("P1",), seconds=2)
    assert close["changing_window_mask"][0]
    after_close = occupancy_diagnostics([_row("P1", "00:00:00.999938", "00:00:02")], speakers=("P1",), seconds=2)
    assert not after_close["changing_window_mask"].any()


def test_union_adjacency_cap_and_zero_tick_overlap_episode():
    records = [_row("P1", "00:00:00", "00:00:00.500000"), _row("P1", "00:00:00.500000", "00:00:01"),
               _row("P2", "00:00:00.100000", "00:00:00.200000")]
    result = occupancy_diagnostics(records, speakers=("P1", "P2"), seconds=1)
    assert result["union_intervals"]["P1"] == [(0, 2_000_000)]
    assert result["continuous_overlap_episodes"][0]["close_tick_indices"] == []
    capped = occupancy_diagnostics([_row("P1", "00:00:00", "00:00:01"), _row("P2", "00:00:00", "00:00:01"),
                                    _row("P3", "00:00:00.120000", "00:00:00.180000")], speakers=("P1", "P2", "P3"), seconds=1)
    assert not capped["changing_window_mask"][0]  # 2 -> 3 does not change capped occupancy.


def test_nearest_excludes_all_same_tick_rows_and_uses_earliest_ties():
    fit = np.array([[0.], [.25], [.5], [5.]])
    result = nearest_support(fit, np.array([[2.75]]), np.array([7, 7, 7, 8]))
    assert result["FIT_leave_tick_out_distance"][0] == 5
    assert result["FIT_nearest_indices"][0] == 3
    assert result["DEV_nearest_indices"][0] == 2
