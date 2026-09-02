from __future__ import annotations

from dataclasses import replace

import pytest

from autorole.hardware.runtime_operator_cost_model import (
    ScheduleObservation,
    predicted_saved_cycles,
)
from autorole.hardware.runtime_operator_cost_validation import (
    FROZEN_COST_MODEL,
    MAX_PREDICTION_ERROR_CYCLES,
    PROSPECTIVE_OCCUPANCIES,
    PROSPECTIVE_SHAPES,
    prospective_artifact_specs,
    summarize_prospective_cost_validation,
)
from autorole.hardware.runtime_profile import RuntimeProfileCapture


def _specs():
    return prospective_artifact_specs(
        {
            shape.label: chr(ord("a") + index) * 64
            for index, shape in enumerate(PROSPECTIVE_SHAPES)
        }
    )


def _capture(spec, occupancy: int, batch: int, cycles: tuple[int, ...]):
    return RuntimeProfileCapture(
        schema="message_aware_runtime_profile_v2",
        artifact=spec.label,
        checkpoint_sha256=spec.checkpoint_sha256,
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
        checksum=f"{list(_specs()).index(spec) + occupancy:08x}",
        message_operator=spec.message_operator,
    )


def _passing_matrix():
    specs = _specs()
    captures = {}
    resources = {}
    for spec in specs:
        captures[spec.label] = {}
        resources[spec.label] = {}
        predicted = predicted_saved_cycles(
            FROZEN_COST_MODEL,
            spec.operator_spec(),
            ScheduleObservation(
                operator_label=spec.label,
                occupancy=4,
                reference_batch=2,
                target_batch=4,
                reference_median_cycles=20_000,
                target_median_cycles=19_000,
                reference_p95_cycles=20_000,
                target_p95_cycles=19_000,
            ),
        )
        reference = 20_000
        target = reference - round(predicted)
        for occupancy in PROSPECTIVE_OCCUPANCIES:
            captures[spec.label][occupancy] = {
                2: (
                    _capture(spec, occupancy, 2, (reference,) * 2048),
                    _capture(spec, occupancy, 2, (reference,) * 2048),
                ),
                4: (_capture(spec, occupancy, 4, (target,) * 2048),),
            }
            resources[spec.label][occupancy] = {
                2: {"flash_bytes": 20_000, "static_ram_bytes": 10_000},
                4: {"flash_bytes": 20_032, "static_ram_bytes": 10_576},
            }
    return specs, captures, resources


def test_prospective_roster_and_frozen_model_are_exact() -> None:
    assert [(shape.label, shape.seed) for shape in PROSPECTIVE_SHAPES] == [
        ("shape_mid12", 92011),
        ("shape_mid24", 92024),
    ]
    assert [spec.label for spec in _specs()] == [
        "1layer_mid12",
        "2layer_mid12",
        "1layer_mid24",
        "2layer_mid24",
    ]
    assert FROZEN_COST_MODEL.fixed_cycles_per_eliminated_call == pytest.approx(
        83.7384645601744
    )
    assert FROZEN_COST_MODEL.log_weight_span_cycles == pytest.approx(
        43.82232943898046
    )
    assert MAX_PREDICTION_ERROR_CYCLES == 96.0


def test_prospective_validation_passes_all_eight_unfitted_cells() -> None:
    specs, captures, resources = _passing_matrix()

    result = summarize_prospective_cost_validation(specs, captures, resources)

    assert result["primary_gate_passed"] is True
    assert result["frozen_model"]["prospective_refit"] is False
    assert len(
        [
            cell
            for artifact in result["artifacts"].values()
            for cell in artifact["occupancies"].values()
        ]
    ) == 8


def test_prospective_validation_rejects_a_prediction_error_over_96_cycles() -> None:
    specs, captures, resources = _passing_matrix()
    target = captures["1layer_mid12"][4][4][0]
    captures["1layer_mid12"][4][4] = (
        replace(target, cycles=tuple(value + 100 for value in target.cycles)),
    )

    result = summarize_prospective_cost_validation(specs, captures, resources)

    assert result["gates"][
        "median_and_p95_prediction_error_at_most_96_cycles_every_cell"
    ] is False
    assert result["primary_gate_passed"] is False


def test_prospective_validation_rejects_two_layer_ordering_reversal() -> None:
    specs, captures, resources = _passing_matrix()
    one = captures["1layer_mid24"][6][4][0]
    two = captures["2layer_mid24"][6][4][0]
    captures["2layer_mid24"][6][4] = (
        replace(two, cycles=one.cycles),
    )

    result = summarize_prospective_cost_validation(specs, captures, resources)

    assert result["gates"][
        "two_layer_savings_exceed_one_layer_same_shape_every_cell"
    ] is False
    assert result["primary_gate_passed"] is False


def test_prospective_validation_rejects_cross_operator_identity() -> None:
    specs, captures, resources = _passing_matrix()
    target = captures["2layer_mid12"][4][4][0]
    captures["2layer_mid12"][4][4] = (
        replace(target, message_operator="one_layer_relu_mean_sum"),
    )

    with pytest.raises(ValueError, match="identity changed"):
        summarize_prospective_cost_validation(specs, captures, resources)
