from dataclasses import replace

from autorole.hardware.runtime_profile import RuntimeProfileCapture
from autorole.hardware.runtime_schedule_rule import (
    ScheduleArtifactSpec,
    estimated_batch4_extra_static_ram_bytes,
    select_message_batch,
    summarize_schedule_rule_validation,
)


def _specs() -> tuple[ScheduleArtifactSpec, ...]:
    return (
        ScheduleArtifactSpec(
            "one_layer_small", "a" * 64, "one_layer_relu_mean_sum", 8, 8, False
        ),
        ScheduleArtifactSpec(
            "one_layer_current",
            "b" * 64,
            "one_layer_relu_mean_sum",
            12,
            16,
            False,
        ),
        ScheduleArtifactSpec(
            "one_layer_wide",
            "c" * 64,
            "one_layer_relu_mean_sum",
            20,
            32,
            False,
        ),
        ScheduleArtifactSpec(
            "trained_current",
            "d" * 64,
            "two_layer_relu_mean_max",
            12,
            16,
            True,
        ),
        ScheduleArtifactSpec(
            "trained_trajectory",
            "e" * 64,
            "two_layer_relu_mean_max",
            12,
            16,
            True,
        ),
    )


def _capture(
    spec: ScheduleArtifactSpec,
    occupancy: int,
    batch: int,
    cycles: tuple[int, ...],
) -> RuntimeProfileCapture:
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
    for index, spec in enumerate(specs):
        captures[spec.label] = {}
        resources[spec.label] = {}
        for occupancy in (4, 6):
            reference = 1000 + index * 100 + occupancy
            ratio = 0.95 if select_message_batch(spec, occupancy) == 4 else 0.99
            target = round(reference * ratio)
            captures[spec.label][occupancy] = {
                2: (
                    _capture(spec, occupancy, 2, (reference,) * 2048),
                    _capture(spec, occupancy, 2, (reference,) * 2048),
                ),
                4: (_capture(spec, occupancy, 4, (target,) * 2048),),
            }
            resources[spec.label][occupancy] = {
                2: {"flash_bytes": 20_000, "static_ram_bytes": 10_000},
                4: {
                    "flash_bytes": 20_032,
                    "static_ram_bytes": 10_000
                    + estimated_batch4_extra_static_ram_bytes(spec),
                },
            }
    return specs, captures, resources


def test_frozen_schedule_rule_uses_only_shape_cardinality_and_scratch():
    small, current, wide, trained, _ = _specs()

    assert select_message_batch(small, 1) == 1
    assert select_message_batch(small, 2) == 2
    assert select_message_batch(current, 4) == 4
    assert select_message_batch(trained, 6) == 4
    assert select_message_batch(wide, 4) == 2
    assert select_message_batch(small, 6, max_extra_static_ram_bytes=100) == 2
    assert estimated_batch4_extra_static_ram_bytes(small) == 576
    assert estimated_batch4_extra_static_ram_bytes(current) == 576
    assert estimated_batch4_extra_static_ram_bytes(wide) == 640


def test_schedule_rule_validation_passes_only_on_held_out_decisions():
    specs, captures, resources = _passing_matrix()

    summary = summarize_schedule_rule_validation(specs, captures, resources)

    assert summary["primary_gate_passed"] is True
    assert summary["artifacts"]["one_layer_wide"]["occupancies"]["6"][
        "selected_batch"
    ] == 2
    assert summary["artifacts"]["trained_current"]["occupancies"]["4"][
        "selected_batch"
    ] == 4


def test_schedule_rule_rejects_underperforming_selected_batch4():
    specs, captures, resources = _passing_matrix()
    target = captures["one_layer_current"][6][4][0]
    captures["one_layer_current"][6][4] = (
        replace(target, cycles=(target.cycles[0] + 100,) * 2048),
    )

    summary = summarize_schedule_rule_validation(specs, captures, resources)

    assert summary["gates"][
        "selected_batch4_median_and_p95_at_least_2_percent_faster_every_cell"
    ] is False
    assert summary["primary_gate_passed"] is False


def test_schedule_rule_rejects_material_missed_wide_batch4_gain():
    specs, captures, resources = _passing_matrix()
    reference = captures["one_layer_wide"][6][2][0].cycles[0]
    target = captures["one_layer_wide"][6][4][0]
    captures["one_layer_wide"][6][4] = (
        replace(target, cycles=(round(reference * 0.95),) * 2048),
    )

    summary = summarize_schedule_rule_validation(specs, captures, resources)

    assert summary["gates"][
        "rejected_batch4_missed_median_and_p95_benefit_below_2_percent_every_cell"
    ] is False
    assert summary["primary_gate_passed"] is False


def test_schedule_rule_rejects_cross_operator_or_checkpoint_substitution():
    specs, captures, resources = _passing_matrix()
    target = captures["trained_current"][4][4][0]
    captures["trained_current"][4][4] = (
        replace(target, message_operator="one_layer_relu_mean_sum"),
    )

    try:
        summarize_schedule_rule_validation(specs, captures, resources)
    except ValueError as error:
        assert "frozen identity" in str(error)
    else:
        raise AssertionError("operator substitution must fail closed")


def test_schedule_rule_rejects_an_underestimated_static_ram_cost():
    specs, captures, resources = _passing_matrix()
    resources["one_layer_small"][4][4]["static_ram_bytes"] = 10_600

    summary = summarize_schedule_rule_validation(specs, captures, resources)

    assert summary["gates"][
        "conservative_static_ram_estimate_covers_actual_every_cell"
    ] is False
    assert summary["primary_gate_passed"] is False
