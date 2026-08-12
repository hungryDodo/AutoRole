from __future__ import annotations

import json

import pytest

from autorole.hardware.mailbox_phase_profile import (
    MailboxPhaseConfig,
    MailboxPhaseProfiler,
    parse_boot_contract,
)


BOOT = (
    "AR1 BOOT node=4 quant=continuous_q7_v2 task_scale_log2=0 role_mode=continuous "
    "role_action_contract=continuous_q7_role_decoder_v1 mailbox_schema=1 "
    "mailbox_slot_order=sender_id_ascending_compact_v1 "
    "mailbox_link_mode=firmware_constant_q7_127 message_dim=12 max_neighbors=6 meta_dim=4 "
    "cycle_hz=32768 profile_hz=64000000 base_ms=20 inference_stride=4 "
    "state_depth=4 identify_leds=0 identify_pattern=0 identify_period_ms=1000 "
    "identify_on_ms=200 kernel=cmsis_s8_s32_tile kernel_scratch=384 "
    "activation_workspace=892 inference_scratch=1276 cmsis_nn=1 "
    "cmsis_tile=16 cmsis_message_batch=2"
)


def _step(seq: int, neighbors: int, cycles: int = 1_200_000) -> str:
    return (
        f"AR1 STEP node=4 seq={seq} neighbors={neighbors} cycles={cycles} "
        "role_legacy=sense latent=0,0,0,0,0 action=1,1,1,1,1 "
        "head_active=1,1 task0=0"
    )


MEM = "AR1 MEM node=4 stack_free=500,400,450,420,430 stack_size=2048,4096,2048,2048,2048"


class FakeSerial:
    def __init__(self, lines: list[str]):
        self.lines = [f"{line}\n".encode() for line in lines]
        self.writes: list[bytes] = []
        self.reset_calls = 0

    def reset_input_buffer(self) -> None:
        self.reset_calls += 1

    def readline(self) -> bytes:
        return self.lines.pop(0) if self.lines else b""

    def write(self, payload: bytes) -> int:
        self.writes.append(payload)
        return len(payload)


def test_parse_boot_contract_requires_the_frozen_runtime():
    contract = parse_boot_contract(BOOT)
    assert contract["node"] == 4
    assert contract["profile_hz"] == 64_000_000
    assert contract["kernel"] == "cmsis_s8_s32_tile"
    assert contract["cmsis_tile"] == 16
    assert contract["cmsis_message_batch"] == 2
    assert contract["inference_stride"] == 4
    assert contract["base_ms"] == 20
    assert contract["state_depth"] == 4
    assert contract["identify_leds"] == 0
    assert contract["identify_pattern"] == 0
    assert contract["identify_period_ms"] == 1000
    assert contract["identify_on_ms"] == 200
    assert contract["kernel_scratch"] == 384
    assert contract["activation_workspace"] == 892
    assert contract["inference_scratch"] == 1276
    assert contract["role_mode"] == "continuous"
    assert contract["role_action_contract"] == "continuous_q7_role_decoder_v1"
    assert contract["mailbox_slot_order"] == "sender_id_ascending_compact_v1"
    assert contract["mailbox_link_mode"] == "firmware_constant_q7_127"


@pytest.mark.parametrize(
    "line",
    [
        BOOT.replace(" role_mode=continuous", ""),
        BOOT.replace("role_mode=continuous", "role_mode=continuous_latent"),
    ],
)
def test_parse_boot_contract_rejects_missing_or_noncanonical_role_mode(line: str):
    with pytest.raises(ValueError, match="role_mode"):
        parse_boot_contract(line)


def test_parse_boot_contract_rejects_missing_mailbox_schema_and_dimensions() -> None:
    with pytest.raises(ValueError, match="runtime contract"):
        parse_boot_contract(
            "AR1 BOOT node=4 quant=continuous_q7_v2 task_scale_log2=0 role_mode=continuous "
            "profile_hz=64000000 inference_stride=4 cmsis_nn=1 cmsis_tile=16 "
            "cmsis_message_batch=2 kernel=cmsis_s8_s32_tile"
        )


def test_parse_boot_contract_rejects_role_action_mismatch() -> None:
    with pytest.raises(ValueError, match="role mode and action"):
        parse_boot_contract(
            BOOT.replace(
                "role_action_contract=continuous_q7_role_decoder_v1",
                "role_action_contract=legacy_q8_role_table_v1",
            )
        )


@pytest.mark.parametrize(
    "line",
    [
        BOOT.replace(" quant=continuous_q7_v2", ""),
        BOOT.replace(" task_scale_log2=0", ""),
        BOOT.replace("quant=continuous_q7_v2", "quant=bogus"),
        BOOT.replace("task_scale_log2=0", "task_scale_log2=999"),
        BOOT.replace("quant=continuous_q7_v2", "quant=legacy_q7_v1"),
        BOOT.replace("task_scale_log2=0", "task_scale_log2=1"),
    ],
)
def test_parse_boot_contract_rejects_missing_or_inconsistent_quantization(line: str) -> None:
    with pytest.raises(ValueError, match="quant|task"):
        parse_boot_contract(line)


def test_parse_boot_contract_accepts_scaled_continuous_and_legacy_contracts() -> None:
    scaled = parse_boot_contract(
        BOOT.replace("continuous_q7_v2", "continuous_q7_task_scale_v3").replace(
            "task_scale_log2=0", "task_scale_log2=1"
        )
    )
    assert scaled["task_scale_log2"] == 1
    legacy = parse_boot_contract(
        BOOT.replace("continuous_q7_v2", "legacy_q7_v1")
        .replace("role_mode=continuous", "role_mode=legacy_discrete")
        .replace(
            "role_action_contract=continuous_q7_role_decoder_v1",
            "role_action_contract=legacy_q8_role_table_v1",
        )
    )
    assert legacy["quant"] == "legacy_q7_v1"


@pytest.mark.parametrize("suffix", [" mailbox_schema=1", " unknown=1"])
def test_parse_boot_contract_rejects_duplicate_or_unknown_fields(suffix: str) -> None:
    with pytest.raises(ValueError, match="unknown, empty, or duplicate"):
        parse_boot_contract(BOOT + suffix)


def test_same_boot_empty_then_four_neighbor_profile(tmp_path):
    lines = ["old output", BOOT, "AR1 CLEAR_OK node=4"]
    lines += [_step(seq, 0) for seq in range(16)] + [MEM, MEM]
    lines += ["AR1 CLEAR_OK node=4"]
    lines += [f"AR1 RX_OK node=4 src={src} seq=1 neighbors={src + 1}" for src in range(4)]
    lines += [_step(12 + neighbors, neighbors) for neighbors in range(4)]
    lines += [_step(seq + 16, 4, 1_240_000) for seq in range(16)] + [MEM, MEM]
    port = FakeSerial(lines)
    raw = tmp_path / "profile.jsonl"

    result = MailboxPhaseProfiler(
        port,
        MailboxPhaseConfig(node_id=4, min_steps=16, min_mem=2, refresh_delay_s=0),
        sleep=lambda _: None,
    ).run(raw)

    assert result["passed"] is True
    assert result["same_boot"] is True
    assert result["phases"]["empty"]["neighbors"] == 0
    assert result["phases"]["full"]["neighbors"] == 4
    assert result["phases"]["full"]["step_count"] == 16
    assert result["phases"]["full"]["p95_latency_ms"] == pytest.approx(19.375)
    assert port.reset_calls == 1
    assert port.writes[0] == b"AR1 CLEAR\n"
    assert port.writes.count(b"AR1 CLEAR\n") == 2
    rx = [item for item in port.writes if item.startswith(b"AR1 RX src=")]
    assert {int(item.split()[2].split(b"=")[1]) for item in rx} == {0, 1, 2, 3}
    assert len(rx) == (1 + 4 + 16) * 4
    records = [json.loads(line) for line in raw.read_text().splitlines()]
    assert not any(record.get("line") == "old output" for record in records)
    assert records[-1]["discarded_preboot_lines"] == 1
    assert records[-1]["event"] == "mailbox_phase_summary"


def test_second_boot_invalidates_same_boot_claim(tmp_path):
    lines = [BOOT, "AR1 CLEAR_OK node=4", *[_step(seq, 0) for seq in range(16)], MEM, MEM]
    lines += [BOOT]
    port = FakeSerial(lines)

    with pytest.raises(ValueError, match="second AR1 BOOT"):
        MailboxPhaseProfiler(
            port,
            MailboxPhaseConfig(node_id=4, min_steps=16, min_mem=2, refresh_delay_s=0),
            sleep=lambda _: None,
        ).run(tmp_path / "profile.jsonl")


def test_contract_rejects_wrong_kernel_before_collecting(tmp_path):
    port = FakeSerial([BOOT.replace("cmsis_tile=16", "cmsis_tile=64")])

    with pytest.raises(ValueError, match="cmsis_tile"):
        MailboxPhaseProfiler(port, MailboxPhaseConfig(node_id=4)).run(
            tmp_path / "profile.jsonl"
        )


def test_contract_rejects_role_mode_mismatch_before_collecting(tmp_path):
    port = FakeSerial([
        BOOT.replace("role_mode=continuous", "role_mode=legacy_discrete").replace(
            "role_action_contract=continuous_q7_role_decoder_v1",
            "role_action_contract=legacy_q8_role_table_v1",
        )
    ])

    with pytest.raises(ValueError, match="role_mode"):
        MailboxPhaseProfiler(port, MailboxPhaseConfig(node_id=4)).run(
            tmp_path / "profile.jsonl"
        )
