from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from autorole.export.integer_reference import IntegerAutoRoleReference


ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "firmware/nrf52840/generated/weights_autorole.h"


HARNESS = r"""
#include <stdint.h>
#include <stdio.h>

#include "int8_nn.h"
#include "mailbox.h"

static void print_vec(const int8_t* values, int count) {
  for (int i = 0; i < count; ++i) {
    if (i) printf(",");
    printf("%d", static_cast<int>(values[i]));
  }
}

int main() {
  AutoRoleState state;
  Mailbox mailbox;
  autorole_init(&state);
  mailbox_init(&mailbox);

  int8_t payload[AUTOROLE_MESSAGE_DIM];
  for (int i = 0; i < AUTOROLE_MESSAGE_DIM; ++i) payload[i] = static_cast<int8_t>(i * 13 - 40);
  mailbox_update(&mailbox, 7, 1, payload);

  for (int step = 0; step < 3; ++step) {
    int8_t sensor[AUTOROLE_SENSOR_DIM];
    uint8_t mask[AUTOROLE_SENSOR_DIM];
    for (int i = 0; i < AUTOROLE_SENSOR_DIM; ++i) {
      sensor[i] = static_cast<int8_t>(step * 11 + i * 7 - 24);
      mask[i] = static_cast<uint8_t>((step + i) % 3 != 1);
    }
    mailbox_tick(&mailbox, 4);
    autorole_step(&state, sensor, mask, &mailbox);

    printf("%d|%d|", step, static_cast<int>(state.role));
    print_vec(state.hidden, AUTOROLE_HIDDEN_DIM);
    printf("|");
    print_vec(state.role_latent, AUTOROLE_ROLE_COUNT);
    printf("|%u,%u,%u,%u,%u|",
           static_cast<unsigned int>(state.action.sensing_q8),
           static_cast<unsigned int>(state.action.communication_q8),
           static_cast<unsigned int>(state.action.compute_q8),
           static_cast<unsigned int>(state.action.message_q8),
           static_cast<unsigned int>(state.action.task_q8));
    print_vec(state.outgoing, AUTOROLE_MESSAGE_DIM);
    printf("|");
    print_vec(state.task_logits, AUTOROLE_TASK_DIM);
    printf("\n");
  }
  return 0;
}
"""


def _parse_vector(text: str) -> np.ndarray:
    return np.fromstring(text, sep=",", dtype=np.int16).astype(np.int8)


def test_python_integer_reference_matches_cpp_golden(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required for the C++ golden parity test")

    harness = tmp_path / "int8_golden.cpp"
    binary = tmp_path / "int8_golden"
    harness.write_text(HARNESS, encoding="utf-8")
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            f"-I{ROOT / 'firmware/nrf52840/include'}",
            f"-I{ROOT / 'firmware/nrf52840/generated'}",
            str(harness),
            str(ROOT / "firmware/nrf52840/src/int8_nn.cpp"),
            str(ROOT / "firmware/nrf52840/src/mailbox.cpp"),
            str(ROOT / "firmware/nrf52840/src/roles.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    cpp_lines = subprocess.run(
        [str(binary)], check=True, capture_output=True, text=True
    ).stdout.strip().splitlines()

    reference = IntegerAutoRoleReference.from_header(HEADER)
    state = reference.initial_state()
    slots = reference.empty_slots()
    slots[0].payload[:] = np.array(
        [i * 13 - 40 for i in range(reference.message_dim)], dtype=np.int8
    )
    slots[0].valid = True

    assert len(cpp_lines) == 3
    for step, line in enumerate(cpp_lines):
        slots[0].age += 1
        if slots[0].age > 4:
            slots[0].valid = False
        sensor = np.array(
            [step * 11 + i * 7 - 24 for i in range(reference.sensor_dim)], dtype=np.int8
        )
        mask = np.array(
            [(step + i) % 3 != 1 for i in range(reference.sensor_dim)], dtype=np.uint8
        )
        state = reference.step(state, sensor, mask, slots)

        (
            cpp_step,
            cpp_role,
            cpp_hidden,
            cpp_role_latent,
            cpp_action,
            cpp_outgoing,
            cpp_task,
        ) = line.split("|")
        assert int(cpp_step) == step
        assert int(cpp_role) == state.role
        np.testing.assert_array_equal(_parse_vector(cpp_hidden), state.hidden)
        np.testing.assert_array_equal(_parse_vector(cpp_role_latent), state.role_latent)
        np.testing.assert_array_equal(
            np.fromstring(cpp_action, sep=",", dtype=np.uint8), state.action.gates
        )
        np.testing.assert_array_equal(_parse_vector(cpp_outgoing), state.outgoing)
        np.testing.assert_array_equal(_parse_vector(cpp_task), state.task_logits)
