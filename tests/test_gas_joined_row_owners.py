from copy import deepcopy

import pytest

from autorole.data.gas_member_byte_adapter import adapt_member_row
from autorole.models.gas_joined_payloads import JoinedPayloadTimeline
from autorole.models.gas_joined_row_owners import validate_joined_row_owners


def _line():
    fields = [b"0"] * 92
    for node in range(9):
        fields[11 + 9 * node] = b"1"
        fields[12 + 9 * node:20 + 9 * node] = [b"100"] * 8
    return b" ".join(fields)


def _fixture():
    line = _line()
    with JoinedPayloadTimeline() as joined:
        joined.boundary({"boundary": "row_begin", "second": 0, "sample": 0, "row_bytes": line})
        output, _ = adapt_member_row(line, expected_width=92, selected_nodes=(2,), capture_parser_work=True)
        del output
        joined.boundary({"boundary": "row_end", "second": 0, "sample": 0})
    return joined.record(), {"expected_width": 92, "selected_nodes": [2]}, [(0, line)]


def test_actual_adapter_parser_owner_fragment_is_qualified():
    timeline, frontend, rows = _fixture()
    summary = validate_joined_row_owners(timeline, frontend, original_rows=rows)
    assert summary["row_count"] == 1 and summary["templates_checked"] == 1


@pytest.mark.parametrize("mutate", [
    lambda timeline: next(iter(timeline["row_templates"].values()))["events"][1].__setitem__("bytes", 4),
    lambda timeline: next(iter(timeline["row_templates"].values()))["events"][5].__setitem__("kind", "production_last_use"),
    lambda timeline: next(iter(timeline["row_templates"].values()))["events"].pop(),
])
def test_rejects_size_release_or_recipe_tampering(mutate):
    timeline, frontend, rows = _fixture(); mutate(timeline)
    with pytest.raises(ValueError): validate_joined_row_owners(timeline, frontend, original_rows=rows)
