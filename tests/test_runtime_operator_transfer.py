from dataclasses import replace

from autorole.hardware.runtime_operator_transfer import (
    MESSAGE_OPERATOR,
    summarize_operator_transfer_matrix,
)
from autorole.hardware.runtime_profile import RuntimeProfileCapture
from autorole.hardware.runtime_shape_benchmark import OCCUPANCIES, SHAPES


def _capture(
    shape: str,
    occupancy: int,
    batch: int,
    cycles: tuple[int, ...],
) -> RuntimeProfileCapture:
    return RuntimeProfileCapture(
        schema="message_aware_runtime_profile_v2",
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
        message_operator=MESSAGE_OPERATOR,
    )


def _passing_matrix():
    captures = {}
    resources = {}
    ratios = {1: 1.005, 2: 0.99, 4: 0.96, 6: 0.94}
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


def test_operator_transfer_gate_requires_exact_safe_cross_shape_effect():
    captures, resources = _passing_matrix()

    summary = summarize_operator_transfer_matrix(captures, resources)

    assert summary["primary_gate_passed"] is True
    assert summary["occupancy6_material_shape_count"] == 3
    assert summary["matrix"]["message_operator"] == MESSAGE_OPERATOR


def test_operator_transfer_gate_rejects_wrong_operator():
    captures, resources = _passing_matrix()
    wrong = captures["shape_wide"][4][2]
    captures["shape_wide"][4][2] = replace(
        wrong,
        message_operator="two_layer_relu_mean_max",
    )

    try:
        summarize_operator_transfer_matrix(captures, resources)
    except ValueError as error:
        assert "metadata disagrees" in str(error)
    else:
        raise AssertionError("wrong operator must fail closed")


def test_operator_transfer_gate_requires_two_material_shapes():
    captures, resources = _passing_matrix()
    for spec in SHAPES[:2]:
        capture = captures[spec.label][6][2]
        reference = 1000 + list(SHAPES).index(spec) * 100
        captures[spec.label][6][2] = replace(
            capture,
            cycles=(round(reference * 0.98),) * 4,
        )

    summary = summarize_operator_transfer_matrix(captures, resources)

    assert summary["occupancy6_material_shape_count"] == 1
    assert summary["primary_gate_passed"] is False


def test_operator_transfer_gate_rejects_occupancy_one_and_middle_regression():
    captures, resources = _passing_matrix()
    occupancy_one = captures["shape_small"][1][2]
    captures["shape_small"][1][2] = replace(
        occupancy_one,
        cycles=(1020,) * 4,
    )
    middle = captures["shape_current"][2][2]
    captures["shape_current"][2][2] = replace(middle, cycles=(1200,) * 4)

    summary = summarize_operator_transfer_matrix(captures, resources)

    assert summary["gates"][
        "occupancy1_median_and_p95_regression_below_1_percent_all_shapes"
    ] is False
    assert summary["gates"][
        "occupancy2_and_4_median_and_p95_nonregression_all_shapes"
    ] is False
    assert summary["primary_gate_passed"] is False
