from dataclasses import replace
from pathlib import Path

import pytest

from autorole.hardware.runtime_batch_frontier import (
    FRONTIER_OCCUPANCIES,
    load_retained_shape_result,
    summarize_batch4_frontier,
)
from autorole.hardware.runtime_profile import RuntimeProfileCapture
from autorole.hardware.runtime_shape_benchmark import SHAPES


def _identity(label: str) -> tuple[str, str]:
    index = [shape.label for shape in SHAPES].index(label)
    return chr(ord("a") + index) * 64, f"{index + 1:08x}"


def _capture(
    label: str,
    occupancy: int,
    batch: int,
    cycles: tuple[int, ...],
) -> RuntimeProfileCapture:
    checkpoint, checksum = _identity(label)
    return RuntimeProfileCapture(
        schema="message_aware_runtime_profile_v1",
        artifact=label,
        checkpoint_sha256=checkpoint,
        kernel="cmsis_s8_s32_tile",
        neighbors=occupancy,
        warmup_steps=64,
        scored_steps=len(cycles),
        profile_hz=64_000_000,
        workspace_bytes=256,
        kernel_scratch_bytes=batch * 256,
        message_batch=batch,
        output_tile=64,
        cycles=cycles,
        checksum=checksum,
    )


def _passing_frontier():
    captures = {}
    resources = {}
    retained = {"matrix": {"shapes": {}}, "captures": {}}
    for spec in SHAPES:
        checkpoint, checksum = _identity(spec.label)
        captures[spec.label] = {}
        resources[spec.label] = {}
        retained["matrix"]["shapes"][spec.label] = {
            "checkpoint_sha256": checkpoint,
            "occupancies": {},
        }
        retained["captures"][spec.label] = {}
        for occupancy in FRONTIER_OCCUPANCIES:
            reference = (100,) * 2048
            target = (90,) * 2048
            captures[spec.label][occupancy] = {
                2: (
                    _capture(spec.label, occupancy, 2, reference),
                    _capture(spec.label, occupancy, 2, reference),
                ),
                4: (_capture(spec.label, occupancy, 4, target),),
            }
            resources[spec.label][occupancy] = {
                2: {"flash_bytes": 20_000, "static_ram_bytes": 10_000},
                4: {"flash_bytes": 20_032, "static_ram_bytes": 10_512},
            }
            retained["matrix"]["shapes"][spec.label]["occupancies"][
                str(occupancy)
            ] = {
                "batch1": {
                    "median_cycles": 110.0,
                    "p95_cycles_nearest_rank": 110,
                }
            }
            retained["captures"][spec.label][
                f"n{occupancy}_batch1"
            ] = {"checksum": checksum}
    return captures, resources, retained


def test_batch4_frontier_passes_only_with_all_six_exact_paired_cells():
    captures, resources, retained = _passing_frontier()

    summary = summarize_batch4_frontier(captures, resources, retained)

    assert summary["primary_gate_passed"] is True
    assert summary["gates"][
        "batch4_median_and_p95_at_least_2_percent_faster_every_cell"
    ] is True
    assert summary["shapes"]["shape_wide"]["occupancies"]["6"][
        "batch4_over_batch2"
    ]["static_ram_delta_bytes"] == 512


def test_batch4_frontier_retains_incremental_tail_and_checksum_failures():
    captures, resources, retained = _passing_frontier()
    target = captures["shape_wide"][6][4][0]
    captures["shape_wide"][6][4] = (
        replace(
            target,
            cycles=(90,) * 1945 + (110,) * 103,
            checksum="deadbeef",
        ),
    )

    summary = summarize_batch4_frontier(captures, resources, retained)

    assert summary["gates"]["exact_output_in_every_cell"] is False
    assert summary["gates"][
        "batch4_median_and_p95_at_least_2_percent_faster_every_cell"
    ] is False
    assert summary["primary_gate_passed"] is False


def test_retained_shape_loader_rejects_unbound_bytes(tmp_path: Path):
    path = tmp_path / "retained.json"
    path.write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_retained_shape_result(path)


def test_batch4_frontier_roster_is_two_high_occupancies_only():
    assert FRONTIER_OCCUPANCIES == (4, 6)
