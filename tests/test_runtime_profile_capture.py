from dataclasses import replace

import pytest

from autorole.hardware.runtime_profile import (
    parse_runtime_profile_capture,
    summarize_runtime_artifact,
)


def _capture(*, rows: tuple[int, ...] = (12, 9, 15, 10)) -> str:
    body = "\n".join(
        f"ARP ROW index={index} cycles={cycles}"
        for index, cycles in enumerate(rows)
    )
    return (
        "boot noise\n"
        "ARP BOOT schema=message_aware_runtime_profile_v1 artifact=tracked_q7 "
        f"checkpoint={'a' * 64} kernel=cmsis_s8_s32_tile neighbors=6 "
        f"warmup=64 steps={len(rows)} profile_hz=64000000 workspace=180 "
        "kernel_scratch=128 batch=2 tile=64\n"
        f"{body}\n"
        "ARP DONE checksum=0123abcd\n"
    )


def test_runtime_profile_capture_is_strict_and_summarizes_nearest_rank_p95():
    capture = parse_runtime_profile_capture(_capture())

    assert capture.artifact == "tracked_q7"
    assert capture.cycles == (12, 9, 15, 10)
    assert capture.summary() == {
        "count": 4,
        "min_cycles": 9,
        "mean_cycles": 11.5,
        "median_cycles": 11.0,
        "p95_cycles_nearest_rank": 15,
        "max_cycles": 15,
    }


def test_runtime_profile_v2_binds_the_message_operator():
    text = _capture().replace(
        "schema=message_aware_runtime_profile_v1 artifact=tracked_q7",
        "schema=message_aware_runtime_profile_v2 artifact=tracked_q7 "
        "operator=one_layer_relu_mean_sum",
    )

    capture = parse_runtime_profile_capture(text)

    assert capture.schema == "message_aware_runtime_profile_v2"
    assert capture.message_operator == "one_layer_relu_mean_sum"


def test_runtime_profile_v1_rejects_a_nonhistorical_operator():
    capture = parse_runtime_profile_capture(_capture())

    with pytest.raises(ValueError, match="historical operator"):
        replace(capture, message_operator="one_layer_relu_mean_sum")


@pytest.mark.parametrize(
    "mutated, message",
    [
        (_capture().replace("index=1", "index=0"), "duplicate or out of range"),
        (_capture().replace("ARP ROW index=2 cycles=15\n", ""), "missing cycle rows"),
        (_capture() + "ARP DONE checksum=0123abcd\n", "exactly one BOOT and one DONE"),
        (_capture().replace("checkpoint=" + "a" * 64, "checkpoint=abc"), "64 lowercase"),
        (_capture().replace("cycles=12", "cycles=0"), "canonical positive"),
    ],
)
def test_runtime_profile_capture_rejects_incomplete_or_noncanonical_records(
    mutated: str, message: str
):
    with pytest.raises(ValueError, match=message):
        parse_runtime_profile_capture(mutated)


def test_runtime_profile_capture_dataclass_rejects_cycle_count_forgery():
    capture = parse_runtime_profile_capture(_capture())

    with pytest.raises(ValueError, match="cycle row count"):
        replace(capture, scored_steps=5)


def test_runtime_artifact_gate_requires_both_median_and_tail_improvement():
    base = parse_runtime_profile_capture(_capture(rows=(100, 100, 110, 120)))
    scalar = replace(base, kernel="scalar_q7", message_batch=1)
    direct = replace(base, kernel="direct_smlad_q7", message_batch=1)
    batch1_a = replace(base, message_batch=1)
    batch1_b = replace(base, message_batch=1, cycles=(101, 100, 110, 120))
    batch2_a = replace(base, message_batch=2, cycles=(80, 90, 100, 110))
    batch2_b = replace(base, message_batch=2, cycles=(81, 90, 100, 110))
    captures = {
        "scalar": (scalar,),
        "direct": (direct,),
        "cmsis_batch1": (batch1_a, batch1_b),
        "cmsis_batch2": (batch2_a, batch2_b),
    }
    resources = {
        "scalar": {"flash_bytes": 20_000, "static_ram_bytes": 10_000},
        "direct": {"flash_bytes": 20_100, "static_ram_bytes": 10_000},
        "cmsis_batch1": {"flash_bytes": 22_000, "static_ram_bytes": 10_100},
        "cmsis_batch2": {"flash_bytes": 22_032, "static_ram_bytes": 10_228},
    }

    summary = summarize_runtime_artifact(captures, resources)

    assert summary["batch2_over_batch1"]["median_reduction_fraction"] > 0.05
    assert summary["batch2_over_batch1"]["p95_reduction_fraction"] > 0.05
    assert summary["primary_gate_passed"] is True


def test_runtime_artifact_gate_retains_correctness_and_resource_failures():
    base = parse_runtime_profile_capture(_capture(rows=(100, 100, 100, 100)))
    captures = {
        "scalar": (replace(base, kernel="scalar_q7", message_batch=1),),
        "direct": (replace(base, kernel="direct_smlad_q7", message_batch=1),),
        "cmsis_batch1": (
            replace(base, message_batch=1),
            replace(base, message_batch=1),
        ),
        "cmsis_batch2": (
            replace(base, message_batch=2, cycles=(80, 80, 80, 80)),
            replace(
                base,
                message_batch=2,
                cycles=(80, 80, 80, 80),
                checksum="deadbeef",
            ),
        ),
    }
    resources = {
        arm: {"flash_bytes": 20_000, "static_ram_bytes": 10_000}
        for arm in captures
    }
    resources["cmsis_batch2"] = {
        "flash_bytes": 26_000,
        "static_ram_bytes": 12_000,
    }

    summary = summarize_runtime_artifact(captures, resources)

    assert summary["gates"]["exact_output_across_all_arms"] is False
    assert summary["gates"]["static_ram_delta_at_most_1024_bytes"] is False
    assert summary["gates"]["flash_delta_at_most_5120_bytes"] is False
    assert summary["primary_gate_passed"] is False
