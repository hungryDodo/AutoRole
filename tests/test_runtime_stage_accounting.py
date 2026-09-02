from __future__ import annotations

from dataclasses import replace

import pytest

from autorole.hardware.runtime_dense_decomposition import (
    WholeOperatorObservation,
    composition_primitive_map,
)
from autorole.hardware.runtime_profile import RuntimeProfileCapture
from autorole.hardware.runtime_stage_accounting import (
    ARTIFACT_LABELS,
    PROFILE_OCCUPANCY,
    PROFILE_SCORED_STEPS,
    RuntimeStageCapture,
    RuntimeStageRun,
    StageArtifactSpec,
    StageCycleRow,
    parse_runtime_stage_run,
    summarize_runtime_stage_accounting,
)


def _specs() -> tuple[StageArtifactSpec, ...]:
    rows = []
    for index, label in enumerate(ARTIFACT_LABELS):
        one_layer = "one_layer" in label or label.startswith("1layer")
        rows.append(
            StageArtifactSpec(
                label=label,
                checkpoint_sha256=f"{index + 1:064x}",
                message_operator=(
                    "one_layer_relu_mean_sum"
                    if one_layer
                    else "two_layer_relu_mean_max"
                ),
            )
        )
    return tuple(rows)


def _run(
    spec: StageArtifactSpec,
    *,
    batch: int,
    component_values: dict[str, int],
    aggregate: int,
    runtime_total: int,
) -> RuntimeStageRun:
    checksum = f"{ARTIFACT_LABELS.index(spec.label) + 1:08x}"
    runtime = RuntimeProfileCapture(
        schema="message_aware_runtime_profile_v2",
        artifact=spec.label,
        checkpoint_sha256=spec.checkpoint_sha256,
        kernel="cmsis_s8_s32_tile",
        message_operator=spec.message_operator,
        neighbors=PROFILE_OCCUPANCY,
        warmup_steps=64,
        scored_steps=PROFILE_SCORED_STEPS,
        profile_hz=64_000_000,
        workspace_bytes=4096,
        kernel_scratch_bytes=2048,
        message_batch=batch,
        output_tile=64,
        cycles=(runtime_total,) * PROFILE_SCORED_STEPS,
        checksum=checksum,
    )
    stage = RuntimeStageCapture(
        schema="message_aware_runtime_stage_profile_v2",
        artifact=spec.label,
        checkpoint_sha256=spec.checkpoint_sha256,
        kernel="cmsis_s8_s32_tile",
        message_operator=spec.message_operator,
        neighbors=PROFILE_OCCUPANCY,
        warmup_steps=64,
        scored_steps=PROFILE_SCORED_STEPS,
        profile_hz=64_000_000,
        message_batch=batch,
        output_tile=64,
        rows=(
            StageCycleRow(aggregate_total=aggregate, **component_values),
        )
        * PROFILE_SCORED_STEPS,
        checksum=checksum,
        counter="inline_dwt_cyccnt",
    )
    return RuntimeStageRun(runtime=runtime, stage=stage)


def _passing_inputs():
    specs = _specs()
    captures = {}
    observations = []
    for spec in specs:
        one_layer = spec.message_operator == "one_layer_relu_mean_sum"
        reference_components = {
            "setup": 20,
            "fill": 100,
            "dense0": 600,
            "dense2": 0 if one_layer else 500,
            "reduce": 120,
            "finalize": 60,
        }
        target_components = {
            **reference_components,
            "dense0": 400,
            "dense2": 0 if one_layer else 300,
            "reduce": 90,
        }
        reference_aggregate = sum(reference_components.values()) + 50
        target_aggregate = sum(target_components.values()) + 50
        saved = reference_aggregate - target_aggregate
        captures[spec.label] = {
            2: (
                _run(
                    spec,
                    batch=2,
                    component_values=reference_components,
                    aggregate=reference_aggregate,
                    runtime_total=reference_aggregate + 1000,
                ),
                _run(
                    spec,
                    batch=2,
                    component_values=reference_components,
                    aggregate=reference_aggregate,
                    runtime_total=reference_aggregate + 1000,
                ),
            ),
            4: (
                _run(
                    spec,
                    batch=4,
                    component_values=target_components,
                    aggregate=target_aggregate,
                    runtime_total=target_aggregate + 1000,
                ),
            ),
        }
        for occupancy in (4, 6):
            observations.append(
                WholeOperatorObservation(
                    label=spec.label,
                    occupancy=occupancy,
                    primitive_labels=composition_primitive_map()[spec.label],
                    reference_median_cycles=10_000,
                    target_median_cycles=10_000 - saved,
                    reference_p95_cycles=10_100,
                    target_p95_cycles=10_100 - saved,
                    source_sha256="f" * 64,
                )
            )
    return specs, captures, tuple(observations)


def _two_row_capture() -> str:
    checkpoint = "a" * 64
    return "\n".join(
        (
            "ARP BOOT schema=message_aware_runtime_profile_v2 artifact=shape_small "
            f"checkpoint={checkpoint} kernel=cmsis_s8_s32_tile "
            "operator=two_layer_relu_mean_max neighbors=6 warmup=64 steps=2 "
            "profile_hz=64000000 workspace=100 kernel_scratch=20 batch=2 tile=64",
            "ARP ROW index=0 cycles=1000",
            "ARP ROW index=1 cycles=1001",
            "ARP DONE checksum=deadbeef",
            "ARS BOOT schema=message_aware_runtime_stage_profile_v1 artifact=shape_small "
            f"checkpoint={checkpoint} kernel=cmsis_s8_s32_tile "
            "operator=two_layer_relu_mean_max neighbors=6 warmup=64 steps=2 "
            "profile_hz=64000000 batch=2 tile=64",
            "ARS ROW index=0 aggregate=700 setup=20 fill=30 dense0=200 dense2=200 "
            "reduce=100 finalize=50",
            "ARS ROW index=1 aggregate=701 setup=20 fill=31 dense0=200 dense2=200 "
            "reduce=100 finalize=50",
            "ARS DONE checksum=deadbeef",
        )
    )


def test_stage_parser_joins_complete_runtime_and_stage_rows() -> None:
    run = parse_runtime_stage_run(_two_row_capture())

    assert run.runtime.cycles == (1000, 1001)
    assert run.stage.rows[1].aggregate_total == 701
    assert run.stage.rows[0].component_sum == 600


def test_stage_parser_binds_the_v2_inline_counter() -> None:
    text = _two_row_capture().replace(
        "schema=message_aware_runtime_stage_profile_v1 artifact=shape_small",
        "schema=message_aware_runtime_stage_profile_v2 artifact=shape_small",
    ).replace(
        "profile_hz=64000000 batch=2 tile=64\nARS ROW",
        "profile_hz=64000000 batch=2 tile=64 counter=inline_dwt_cyccnt\nARS ROW",
    )

    run = parse_runtime_stage_run(text)

    assert run.stage.schema == "message_aware_runtime_stage_profile_v2"
    assert run.stage.counter == "inline_dwt_cyccnt"

    with pytest.raises(ValueError, match="keys changed"):
        parse_runtime_stage_run(text.replace(" counter=inline_dwt_cyccnt", ""))


def test_stage_parser_rejects_missing_rows_and_cross_record_mismatch() -> None:
    with pytest.raises(ValueError, match="missing rows"):
        parse_runtime_stage_run(
            _two_row_capture().replace(
                "ARS ROW index=1 aggregate=701 setup=20 fill=31 dense0=200 "
                "dense2=200 reduce=100 finalize=50\n",
                "",
            )
        )
    with pytest.raises(ValueError, match="same execution"):
        parse_runtime_stage_run(
            _two_row_capture().replace(
                "ARS DONE checksum=deadbeef", "ARS DONE checksum=feedface"
            )
        )


def test_stage_accounting_closes_all_consumed_rows_and_fusion_signal() -> None:
    specs, captures, observations = _passing_inputs()

    result = summarize_runtime_stage_accounting(specs, captures, observations)

    assert result["primary_accounting_gate_passed"] is True
    assert result["retained_comparison_count"] == 24
    assert result["max_stage_ledger_error_cycles"] == 0
    assert result["max_instrumented_runtime_error_cycles"] == 0
    assert result["max_retained_runtime_error_cycles"] == 0
    assert result["fusion_signal"]["passing_label_count"] == 12
    assert result["fused_epilogue_prototype_warranted"] is True


def test_stage_accounting_rejects_an_unexplained_stage_residual() -> None:
    specs, captures, observations = _passing_inputs()
    target = captures["shape_small"][4][0]
    poisoned_rows = tuple(
        replace(row, aggregate_total=row.aggregate_total + 150)
        for row in target.stage.rows
    )
    captures["shape_small"][4] = (
        replace(target, stage=replace(target.stage, rows=poisoned_rows)),
    )

    result = summarize_runtime_stage_accounting(specs, captures, observations)

    assert result["gates"][
        "all_stage_component_sums_within_96_cycles_of_aggregate"
    ] is False
    assert result["primary_accounting_gate_passed"] is False


def test_stage_accounting_rejects_a_retained_whole_operator_mismatch() -> None:
    specs, captures, observations = _passing_inputs()
    poisoned = list(observations)
    poisoned[0] = replace(
        poisoned[0], target_median_cycles=poisoned[0].target_median_cycles + 200
    )

    result = summarize_runtime_stage_accounting(specs, captures, poisoned)

    assert result["gates"][
        "all_24_retained_runtime_deltas_within_96_cycles_of_aggregate"
    ] is False


def test_one_layer_stage_capture_must_have_no_dense2_work() -> None:
    specs, captures, observations = _passing_inputs()
    target = captures["one_layer_small"][4][0]
    poisoned_rows = tuple(
        replace(row, dense2=1) for row in target.stage.rows
    )
    captures["one_layer_small"][4] = (
        replace(target, stage=replace(target.stage, rows=poisoned_rows)),
    )

    with pytest.raises(ValueError, match="dense2 ledger"):
        summarize_runtime_stage_accounting(specs, captures, observations)
