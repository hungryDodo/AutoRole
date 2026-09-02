from dataclasses import replace
from pathlib import Path

from autorole.hardware.runtime_profile import RuntimeProfileCapture
from autorole.hardware.runtime_shape_benchmark import (
    BATCHES,
    OCCUPANCIES,
    SHAPES,
    materialize_runtime_shapes,
    summarize_shape_occupancy_matrix,
)


def _capture(
    shape: str,
    occupancy: int,
    batch: int,
    cycles: tuple[int, ...],
) -> RuntimeProfileCapture:
    return RuntimeProfileCapture(
        schema="message_aware_runtime_profile_v1",
        artifact=shape,
        checkpoint_sha256=("a" if shape == "shape_small" else "b") * 64,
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
        checksum=f"{occupancy:08x}",
    )


def _passing_matrix():
    captures = {}
    resources = {}
    ratios = {1: 1.02, 2: 0.99, 4: 0.95, 6: 0.90}
    for shape_index, spec in enumerate(SHAPES):
        captures[spec.label] = {}
        resources[spec.label] = {}
        for occupancy in OCCUPANCIES:
            reference = 1000 + shape_index * 100
            target = round(reference * ratios[occupancy])
            captures[spec.label][occupancy] = {
                1: _capture(spec.label, occupancy, 1, (reference,) * 4),
                2: _capture(spec.label, occupancy, 2, (target,) * 4),
            }
            resources[spec.label][occupancy] = {
                1: {"flash_bytes": 20_000, "static_ram_bytes": 10_000},
                2: {"flash_bytes": 20_032, "static_ram_bytes": 10_320},
            }
    return captures, resources


def test_runtime_shape_materialization_is_deterministic_and_non_task(tmp_path: Path):
    first = materialize_runtime_shapes(tmp_path / "first")
    second = materialize_runtime_shapes(tmp_path / "second")

    assert [row.spec for row in first] == list(SHAPES)
    assert [row.checkpoint_sha256 for row in first] == [
        row.checkpoint_sha256 for row in second
    ]
    assert [row.header_sha256 for row in first] == [
        row.header_sha256 for row in second
    ]
    for row in first:
        header = (row.generated_dir / "weights_autorole.h").read_text(
            encoding="utf-8"
        )
        assert f"#define AUTOROLE_HIDDEN_DIM {row.spec.hidden_dim}" in header
        assert f"#define AUTOROLE_MESSAGE_DIM {row.spec.message_dim}" in header
        assert f"#define AUTOROLE_MSG_EMBED_DIM {row.spec.message_embed_dim}" in header
        assert 'AUTOROLE_EXPORT_DATA_FINGERPRINT "synthetic_no_task_data"' in header
        assert "deterministic_runtime_shape_benchmark" in header


def test_shape_occupancy_gate_checks_all_predeclared_cells():
    captures, resources = _passing_matrix()

    summary = summarize_shape_occupancy_matrix(captures, resources)

    assert summary["primary_gate_passed"] is True
    assert summary["gates"][
        "occupancy6_median_and_p95_gain_at_least_5_percent_all_shapes"
    ] is True
    assert summary["shapes"]["shape_current"]["occupancies"]["1"][
        "batch2_over_batch1"
    ]["median_reduction_fraction"] < 0


def test_shape_occupancy_gate_retains_exactness_and_cross_shape_tail_failure():
    captures, resources = _passing_matrix()
    failed = captures["shape_wide"][6][2]
    captures["shape_wide"][6][2] = replace(
        failed,
        cycles=(900, 900, 900, 1300),
        checksum="deadbeef",
    )

    summary = summarize_shape_occupancy_matrix(captures, resources)

    assert summary["gates"]["exact_output_in_every_cell"] is False
    assert summary["gates"][
        "occupancy6_median_and_p95_gain_at_least_5_percent_all_shapes"
    ] is False
    assert summary["primary_gate_passed"] is False


def test_shape_roster_is_fixed_to_three_shapes_four_occupancies_and_two_batches():
    assert [(row.label, row.seed) for row in SHAPES] == [
        ("shape_small", 91001),
        ("shape_current", 91002),
        ("shape_wide", 91003),
    ]
    assert OCCUPANCIES == (1, 2, 4, 6)
    assert BATCHES == (1, 2)
