from __future__ import annotations

import numpy as np
import pytest

from autorole.data.batadal import (
    ALL_SCADA_COLUMNS,
    FLOW_COLUMNS,
    LEVEL_COLUMNS,
    PRESSURE_COLUMNS,
    STATUS_COLUMNS,
    parse_batadal_table,
)


def _all_scada_table(*, spaced: bool = False) -> str:
    header = ["DATETIME", *ALL_SCADA_COLUMNS, "ATT_FLAG"]
    first_values = {
        **{name: 10 + index for index, name in enumerate(LEVEL_COLUMNS)},
        **{name: 20 + index for index, name in enumerate(FLOW_COLUMNS)},
        **{name: index % 2 for index, name in enumerate(STATUS_COLUMNS)},
        **{name: 40 + index for index, name in enumerate(PRESSURE_COLUMNS)},
    }
    second_values = {
        **{name: 110 + index for index, name in enumerate(LEVEL_COLUMNS)},
        **{name: 120 + index for index, name in enumerate(FLOW_COLUMNS)},
        **{name: (index + 1) % 2 for index, name in enumerate(STATUS_COLUMNS)},
        **{name: 140 + index for index, name in enumerate(PRESSURE_COLUMNS)},
    }
    row_one = [
        "04/07/16 00",
        *(str(first_values[name]) for name in ALL_SCADA_COLUMNS),
        "-999",
    ]
    row_two = [
        "04/07/16 01",
        *(str(second_values[name]) for name in ALL_SCADA_COLUMNS),
        "1",
    ]
    if spaced:
        header = [f" {field} " for field in header]
        return "\n".join(
            [" , ".join(header), " , ".join(row_one), " , ".join(row_two)]
        )
    return "\n".join([",".join(header), ",".join(row_one), ",".join(row_two)])


def test_parser_retains_frozen_all_scada_groups_in_order_with_whitespace() -> None:
    table = parse_batadal_table(_all_scada_table(spaced=True))

    assert table.all_scada_columns == ALL_SCADA_COLUMNS
    assert ALL_SCADA_COLUMNS[7:11] == ("F_PU1", "S_PU1", "F_PU2", "S_PU2")
    assert table.level_columns == LEVEL_COLUMNS
    assert table.flow_columns == FLOW_COLUMNS
    assert table.status_columns == STATUS_COLUMNS
    assert table.pressure_columns == PRESSURE_COLUMNS
    assert table.all_scada.shape == (2, 43)
    assert table.level_m.tolist() == [[float(10 + index) for index in range(7)], [
        float(110 + index) for index in range(7)
    ]]
    assert table.flow_lps.shape == (2, 12)
    assert table.status.dtype == np.int8
    assert table.status.tolist() == [[index % 2 for index in range(12)], [
        (index + 1) % 2 for index in range(12)
    ]]


def test_parser_rejects_nonbinary_scada_status() -> None:
    payload = _all_scada_table().replace(",1,", ",2,", 1)

    with pytest.raises(ValueError, match="invalid SCADA status"):
        parse_batadal_table(payload)


def test_all_scada_pressure_slice_is_the_existing_pressure_adapter_values() -> None:
    table = parse_batadal_table(_all_scada_table())
    pressure_indices = [table.all_scada_columns.index(name) for name in PRESSURE_COLUMNS]

    assert np.array_equal(table.pressure_m, table.all_scada[:, pressure_indices])
    assert table.pressure_m.dtype == np.float32
