from __future__ import annotations

import csv
import io

import numpy as np
import pytest

from autorole.data.orebro_3dsen import (
    CONDITIONS,
    CSV_HEADER,
    OrebroExperimentCondition,
    ROOM_EXTENT_M,
    _parse_experiment_csv,
    derived_cell_center_coordinates_m,
    nominal_grid_edges,
)


def _csv_bytes(rows: list[list[float]], *, header: tuple[str, ...] = CSV_HEADER) -> bytes:
    text = io.StringIO(newline="")
    writer = csv.writer(text)
    writer.writerow(header)
    writer.writerows(rows)
    return text.getvalue().encode("mac_roman")


def _row(timestamp: float, offset: float = 0.0) -> list[float]:
    return [
        timestamp,
        *(offset + index / 10.0 for index in range(27)),
        21.0,
        21.1,
        21.2,
        21.3,
        30.0,
        31.0,
        32.0,
        33.0,
        270.0,
        0.1,
    ]


def _condition() -> OrebroExperimentCondition:
    return OrebroExperimentCondition(
        1, (2.7, 0.5, 0.9), (1, 0, 1), "small", "off", "closed", "train"
    )


def test_equal_cell_geometry_and_nominal_grid_are_explicitly_derived() -> None:
    coordinates = derived_cell_center_coordinates_m()
    assert coordinates.shape == (27, 3)
    assert np.allclose(coordinates[0], np.asarray(ROOM_EXTENT_M) / 6.0)
    assert np.allclose(coordinates[-1], np.asarray(ROOM_EXTENT_M) * 5.0 / 6.0)
    assert not coordinates.flags.writeable

    edges = nominal_grid_edges()
    assert edges.shape == (2, 108)
    assert not edges.flags.writeable
    assert {(int(src), int(dst)) for src, dst in edges.T} == {
        (int(dst), int(src)) for src, dst in edges.T
    }


def test_condition_split_holds_whole_experiments_and_novel_conditions() -> None:
    by_partition = {
        name: [item.experiment_id for item in CONDITIONS if item.partition == name]
        for name in ("train", "validation", "test")
    }
    assert by_partition == {
        "train": [1, 2, 3, 6, 8, 9],
        "validation": [5, 7],
        "test": [4, 10],
    }
    assert CONDITIONS[3].window == "open"
    assert CONDITIONS[9].artificial_airflow == "tower_fan_iii"
    assert [item.source_cell for item in CONDITIONS] == [
        (1, 0, 1),
        (1, 0, 1),
        (2, 1, 0),
        (0, 2, 2),
        (1, 1, 0),
        (1, 0, 1),
        (1, 0, 2),
        (1, 0, 1),
        (1, 0, 1),
        (1, 1, 2),
    ]


def test_parser_preserves_negative_calibrated_values_jitter_and_protocol_phase() -> None:
    rows = [_row(0.0, -3.0), _row(0.501, -2.0), _row(1.001, -1.0)]
    experiment = _parse_experiment_csv(
        io.BytesIO(_csv_bytes(rows)), _condition(), expected_rows=3
    )
    assert experiment.concentration_ppm.shape == (3, 27)
    assert float(experiment.concentration_ppm[0, 0]) == pytest.approx(-3.0)
    assert experiment.timestamps_s.tolist() == [0.0, 0.501, 1.001]
    assert experiment.protocol_phase.tolist() == [0, 0, 0]
    assert not experiment.concentration_ppm.flags.writeable


@pytest.mark.parametrize(
    "payload,match",
    [
        (_csv_bytes([_row(0.0)], header=("wrong", *CSV_HEADER[1:])), "header changed"),
        (_csv_bytes([_row(0.0), _row(0.7)]), "timestamp cadence changed"),
        (_csv_bytes([_row(0.0)[:-1]]), "changed shape"),
    ],
)
def test_parser_fails_closed_on_source_semantic_drift(payload: bytes, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _parse_experiment_csv(io.BytesIO(payload), _condition(), expected_rows=1 if match != "timestamp cadence changed" else 2)
