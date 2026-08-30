from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ROOT / "firmware/nrf52840/include"
SOURCE = ROOT / "firmware/nrf52840/src"


def _compile_and_run(tmp_path: Path, name: str, source: str, units: list[str]) -> str:
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required for direct-radio host tests")
    harness = tmp_path / f"{name}.cpp"
    binary = tmp_path / name
    harness.write_text(source, encoding="utf-8")
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            f"-I{INCLUDE}",
            str(harness),
            *(str(SOURCE / unit) for unit in units),
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return subprocess.run(
        [str(binary)], check=True, capture_output=True, text=True
    ).stdout.strip()


def test_ble_mailbox_codec_round_trip_and_rejects_bad_frames(tmp_path: Path) -> None:
    output = _compile_and_run(
        tmp_path,
        "codec",
        r'''
#include <stdio.h>
#include "ble_mailbox_codec.h"
int main() {
  int8_t payload[AUTOROLE_MESSAGE_DIM] = {};
  for (int i = 0; i < AUTOROLE_MESSAGE_DIM; ++i) payload[i] = i * 9 - 17;
  uint8_t frame[kAutoRoleBleMailboxFrameBytes] = {};
  BleMailboxPacket packet = {};
  bool encoded = ble_mailbox_encode(7, 513, payload, frame, sizeof(frame));
  int accepted = static_cast<int>(ble_mailbox_decode(frame, sizeof(frame), 3, &packet));
  int self = static_cast<int>(ble_mailbox_decode(frame, sizeof(frame), 7, &packet));
  frame[2] ^= 1U;
  int checksum = static_cast<int>(ble_mailbox_decode(frame, sizeof(frame), 3, &packet));
  printf("%d %d %d %d %u %u %d", encoded, accepted, self, checksum,
         packet.sender_id, packet.sequence, packet.payload[1]);
}
''',
        ["ble_mailbox_codec.cpp"],
    )
    assert output == "1 0 4 3 7 513 -8"


def test_direct_radio_q8_credit_and_window_mapping(tmp_path: Path) -> None:
    output = _compile_and_run(
        tmp_path,
        "schedule",
        r'''
#include <stdio.h>
#include "direct_radio_schedule.h"
int main() {
  DirectRadioScheduleState state = {};
  RoleLatentAction action = {0, 128, 0, 128, 0};
  auto first = direct_radio_plan_step(action, true, state);
  auto second = direct_radio_plan_step(action, true, state);
  auto third = direct_radio_plan_step(action, false, state);
  printf("%u %d %d %u %d %d %u %d %d %u",
         first.receive_window_ms, first.transmit_slot_selected,
         first.transmit_enabled, second.transmit_window_ms,
         second.transmit_slot_selected, second.transmit_enabled,
         third.transmit_window_ms, third.transmit_slot_selected,
         third.transmit_enabled, state.transmit_credit_q8);
}
''',
        ["direct_radio_schedule.cpp"],
    )
    assert output == "125 0 0 50 1 1 0 0 0 129"
