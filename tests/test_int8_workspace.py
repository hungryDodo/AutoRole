from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from autorole.export.int8_export import export_model_header
from autorole.export.integer_reference import IntegerAutoRoleReference
from autorole.utils.config import load_config


ROOT = Path(__file__).resolve().parents[1]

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
  printf("W|%d|%d|%d\n",
         autorole_activation_workspace_bytes(),
         autorole_kernel_scratch_bytes(),
         autorole_inference_scratch_bytes());

  AutoRoleState state;
  Mailbox mailbox;
  autorole_init(&state);
  mailbox_init(&mailbox);
  int8_t payload[AUTOROLE_MESSAGE_DIM];
  for (int i = 0; i < AUTOROLE_MESSAGE_DIM; ++i) {
    payload[i] = static_cast<int8_t>(i * 13 - 40);
  }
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
    printf("|");
    print_vec(state.outgoing, AUTOROLE_MESSAGE_DIM);
    printf("|");
    print_vec(state.task_logits, AUTOROLE_TASK_DIM);
    printf("\n");
  }
  return 0;
}
"""


def _align4(value: int) -> int:
    return (value + 3) & ~3


def _expected_workspace_bytes(model: dict) -> int:
    sensor = int(model["sensor_dim"])
    hidden = int(model["hidden_dim"])
    message = int(model["message_dim"])
    meta = int(model.get("meta_dim", 4))
    sensor_embed = int(model.get("sensor_embed_dim", 16))
    msg_embed = int(model.get("msg_embed_dim", 16))
    roles = int(model["role_count"])
    depth = int(model.get("state_depth", 2))
    state_input = hidden + sensor_embed + 2 * msg_embed + 2
    primary = max(state_input, hidden, roles, hidden + roles)
    sensor_scratch = 2 * sensor + sensor_embed
    mailbox_scratch = 4 * msg_embed + msg_embed + max(message + meta, msg_embed) + msg_embed
    state_scratch = 2 * hidden * (2 if depth > 2 else 1)
    secondary = max(sensor_scratch, mailbox_scratch, state_scratch)
    return _align4(primary) + _align4(secondary)


def _parse_vec(text: str) -> np.ndarray:
    return np.fromstring(text, sep=",", dtype=np.int16).astype(np.int8)


def _compile_and_run(tmp_path: Path, state_depth: int) -> tuple[list[str], Path]:
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required for the C++ workspace parity test")
    cfg = deepcopy(load_config(ROOT / "configs/default.yaml"))
    cfg["model"]["state_depth"] = state_depth
    generated = tmp_path / "generated"
    header = generated / "weights_autorole.h"
    export_model_header(cfg, None, header)
    harness = tmp_path / "workspace_golden.cpp"
    binary = tmp_path / "workspace_golden"
    harness.write_text(HARNESS, encoding="utf-8")
    model = cfg["model"]
    macros = {
        "AUTOROLE_SENSOR_DIM": model["sensor_dim"],
        "AUTOROLE_HIDDEN_DIM": model["hidden_dim"],
        "AUTOROLE_MESSAGE_DIM": model["message_dim"],
        "AUTOROLE_TASK_DIM": model["task_dim"],
        "AUTOROLE_META_DIM": model.get("meta_dim", 4),
        "AUTOROLE_SENSOR_EMBED_DIM": model.get("sensor_embed_dim", 16),
        "AUTOROLE_MSG_EMBED_DIM": model.get("msg_embed_dim", 16),
        "AUTOROLE_ROLE_COUNT": model["role_count"],
        "AUTOROLE_STATE_DEPTH": state_depth,
    }
    command = [compiler, "-std=c++17", f"-I{generated}", f"-I{ROOT / 'firmware/nrf52840/include'}"]
    command.extend(f"-D{key}={value}" for key, value in macros.items())
    command.extend(
        [
            str(harness),
            str(ROOT / "firmware/nrf52840/src/dense_q7.cpp"),
            str(ROOT / "firmware/nrf52840/src/int8_nn.cpp"),
            str(ROOT / "firmware/nrf52840/src/mailbox.cpp"),
            str(ROOT / "firmware/nrf52840/src/roles.cpp"),
            "-o",
            str(binary),
        ]
    )
    subprocess.run(command, check=True, capture_output=True, text=True)
    output = subprocess.run([str(binary)], check=True, capture_output=True, text=True).stdout
    return output.strip().splitlines(), header


@pytest.mark.parametrize("state_depth", [2, 3, 4])
def test_lifetime_workspace_matches_integer_reference(tmp_path, state_depth):
    lines, header = _compile_and_run(tmp_path, state_depth)
    reference = IntegerAutoRoleReference.from_header(header)
    model = deepcopy(load_config(ROOT / "configs/default.yaml"))["model"]
    model["state_depth"] = state_depth

    marker, workspace, kernel, peak = lines[0].split("|")
    assert marker == "W"
    assert int(workspace) == _expected_workspace_bytes(model)
    assert int(kernel) == 0
    assert int(peak) == int(workspace)

    state = reference.initial_state()
    slots = reference.empty_slots()
    slots[0].payload[:] = np.array(
        [i * 13 - 40 for i in range(reference.message_dim)], dtype=np.int8
    )
    slots[0].valid = True
    for step, line in enumerate(lines[1:]):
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
        cpp_step, cpp_role, hidden, latent, outgoing, task = line.split("|")
        assert int(cpp_step) == step
        assert int(cpp_role) == state.role
        np.testing.assert_array_equal(_parse_vec(hidden), state.hidden)
        np.testing.assert_array_equal(_parse_vec(latent), state.role_latent)
        np.testing.assert_array_equal(_parse_vec(outgoing), state.outgoing)
        np.testing.assert_array_equal(_parse_vec(task), state.task_logits)
