from __future__ import annotations

import json

import pytest

from autorole.hardware.mailbox_phase_profile import (
    MailboxPhaseConfig,
    MailboxPhaseProfiler,
    parse_boot_contract,
)


BOOT = (
    "AR1 BOOT node=4 quant=q7 task_scale_log2=0 role_mode=legacy_discrete "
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
