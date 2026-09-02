from __future__ import annotations

from dataclasses import replace

import pytest

from autorole.hardware.runtime_dense_decomposition import (
    COMPOSITION_OCCUPANCIES,
    PRIMITIVE_SHAPES,
    DensePrimitiveCapture,
    WholeOperatorObservation,
    composition_primitive_map,
    dense_primitive_specs,
    parse_dense_primitive_capture,
    summarize_dense_primitive_decomposition,
)


def _specs():
    return dense_primitive_specs(
        {
            shape.label: chr(ord("a") + index) * 64
            for index, shape in enumerate(PRIMITIVE_SHAPES)
        }
    )


def _capture(spec, batch: int, cycles: tuple[int, ...]):
    return DensePrimitiveCapture(
        schema="dense_primitive_profile_v1",
        artifact=spec.label,
        checkpoint_sha256=spec.checkpoint_sha256,
        kernel="cmsis_s8_s32_tile",
        operator=spec.operator_name,
        layer_index=spec.layer_index,
        input_dim=spec.input_dim,
        output_dim=spec.output_dim,
        warmup_steps=64,
        scored_steps=len(cycles),
        profile_hz=64_000_000,
        workspace_bytes=4 * (spec.input_dim + spec.output_dim),
        kernel_scratch_bytes=batch * 64 * 4,
        schedule_rows=batch,
        cycles=cycles,
        checksum=f"{list(_specs()).index(spec) + 1:08x}",
    )


def _passing_inputs():
    specs = _specs()
    captures = {2: {}, 4: {}}
    savings = {}
    for index, spec in enumerate(specs):
        reference = 2000 + index * 100
        saved = 100 + index * 10
        savings[spec.label] = saved
        captures[2][spec.label] = (
            _capture(spec, 2, (reference,) * 2048),
            _capture(spec, 2, (reference,) * 2048),
        )
        captures[4][spec.label] = (
            _capture(spec, 4, (reference - saved,) * 2048),
        )
    observations = []
    for label, primitives in composition_primitive_map().items():
        saved = sum(savings[primitive] for primitive in primitives)
        for occupancy in COMPOSITION_OCCUPANCIES:
            observations.append(
                WholeOperatorObservation(
                    label=label,
                    occupancy=occupancy,
                    primitive_labels=primitives,
                    reference_median_cycles=10_000,
                    target_median_cycles=10_000 - saved,
                    reference_p95_cycles=10_100,
                    target_p95_cycles=10_100 - saved,
                    source_sha256="f" * 64,
                )
            )
    return specs, captures, tuple(observations)


def test_dense_capture_parser_requires_complete_canonical_rows() -> None:
    text = "\n".join(
        (
            "ADP BOOT schema=dense_primitive_profile_v1 artifact=dense_small_l0 "
            f"checkpoint={'a' * 64} kernel=cmsis_s8_s32_tile "
            "operator=message_encoder_0 layer=0 input=8 output=8 warmup=64 "
            "steps=2 profile_hz=64000000 workspace=64 kernel_scratch=512 "
            "schedule_rows=2",
            "ADP ROW index=0 cycles=100",
            "ADP ROW index=1 cycles=101",
            "ADP DONE checksum=deadbeef",
        )
    )

    capture = parse_dense_primitive_capture(text)

    assert capture.cycles == (100, 101)
    assert capture.layer_index == 0
    assert capture.schedule_rows == 2


def test_dense_capture_parser_rejects_unknown_or_missing_records() -> None:
    with pytest.raises(ValueError, match="unknown record"):
        parse_dense_primitive_capture("ADP UNKNOWN value=1\n")
    with pytest.raises(ValueError, match="one BOOT and DONE"):
        parse_dense_primitive_capture("ADP ROW index=0 cycles=1\n")


def test_dense_primitive_roster_freezes_five_shapes_and_two_layers() -> None:
    assert [(shape.label, shape.seed) for shape in PRIMITIVE_SHAPES] == [
        ("shape_small", 91001),
        ("shape_current", 91002),
        ("shape_wide", 91003),
        ("shape_mid12", 92011),
        ("shape_mid24", 92024),
    ]
    assert len(_specs()) == 10
    assert list(composition_primitive_map()) == [
        "shape_small",
        "one_layer_small",
        "shape_current",
        "one_layer_current",
        "shape_wide",
        "one_layer_wide",
        "trained_current",
        "trained_trajectory",
        "1layer_mid12",
        "2layer_mid12",
        "1layer_mid24",
        "2layer_mid24",
    ]


def test_dense_primitive_savings_compose_all_24_whole_operator_cells() -> None:
    specs, captures, observations = _passing_inputs()

    result = summarize_dense_primitive_decomposition(
        specs, captures, observations
    )

    assert result["primary_gate_passed"] is True
    assert result["composition"]["row_count"] == 24
    assert result["composition"]["max_absolute_error_cycles"] == 0
    bindings = {
        row["label"]: row["primitive_checkpoint_binding"]
        for row in result["composition"]["rows"]
    }
    assert bindings["trained_current"] == "dimension_matched_initialized_proxy"
    assert bindings["trained_trajectory"] == "dimension_matched_initialized_proxy"
    assert bindings["shape_current"] == "exact_shape_checkpoint"


def test_dense_composition_rejects_error_over_96_cycles() -> None:
    specs, captures, observations = _passing_inputs()
    target = captures[4]["dense_mid24_l2"][0]
    captures[4]["dense_mid24_l2"] = (
        replace(target, cycles=tuple(value + 100 for value in target.cycles)),
    )

    result = summarize_dense_primitive_decomposition(
        specs, captures, observations
    )

    assert result["gates"][
        "all_24_whole_operator_median_and_p95_errors_at_most_96_cycles"
    ] is False
    assert result["primary_gate_passed"] is False


def test_dense_composition_rejects_a_primitive_mapping_substitution() -> None:
    specs, captures, observations = _passing_inputs()
    poisoned = list(observations)
    poisoned[0] = replace(
        poisoned[0], primitive_labels=("dense_small_l0",)
    )

    with pytest.raises(ValueError, match="duplicate or unbound"):
        summarize_dense_primitive_decomposition(specs, captures, poisoned)
