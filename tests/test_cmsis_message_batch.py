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
CMSIS_STUB = r"""
#pragma once
#include <stdint.h>

static inline int arm_nn_mat_mult_nt_t_s8_s32(const int8_t* lhs,
                                               const int8_t* rhs,
                                               int32_t* dst,
                                               int32_t lhs_rows,
                                               int32_t rhs_rows,
                                               int32_t rhs_cols,
                                               int32_t lhs_offset,
                                               int32_t dst_idx_offset) {
  for (int32_t row = 0; row < lhs_rows; ++row) {
    for (int32_t column = 0; column < rhs_cols; ++column) {
      int32_t accumulator = 0;
      for (int32_t index = 0; index < rhs_rows; ++index) {
        accumulator += (static_cast<int32_t>(lhs[row * rhs_rows + index]) + lhs_offset) *
                       static_cast<int32_t>(rhs[column * rhs_rows + index]);
      }
      dst[row * rhs_cols * dst_idx_offset + column * dst_idx_offset] += accumulator;
    }
  }
  return 0;
}
"""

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
  printf("W|%d|%d|%d\n", autorole_activation_workspace_bytes(),
         autorole_kernel_scratch_bytes(), autorole_inference_scratch_bytes());
  AutoRoleState state;
  Mailbox mailbox;
  autorole_init(&state);
  mailbox_init(&mailbox);
  for (int slot = 0; slot < 5; ++slot) {
    mailbox.slots[slot].sender_id = static_cast<uint16_t>(slot + 10);
    mailbox.slots[slot].seq = 1;
    mailbox.slots[slot].age = static_cast<uint8_t>(slot);
    mailbox.slots[slot].valid = 1;
    for (int d = 0; d < AUTOROLE_MESSAGE_DIM; ++d) {
      mailbox.slots[slot].payload[d] = static_cast<int8_t>(slot * 19 + d * 11 - 61);
    }
  }

  for (int step = 0; step < 3; ++step) {
    if (step == 1) mailbox.slots[1].valid = 0;
    if (step == 2) mailbox.slots[4].valid = 0;
    mailbox_tick(&mailbox, 10);
    int8_t sensor[AUTOROLE_SENSOR_DIM];
    uint8_t mask[AUTOROLE_SENSOR_DIM];
    for (int d = 0; d < AUTOROLE_SENSOR_DIM; ++d) {
      sensor[d] = static_cast<int8_t>(step * 17 + d * 9 - 31);
      mask[d] = static_cast<uint8_t>((step + d) % 3 != 0);
    }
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


def _expected_workspace(model: dict, batch: int) -> int:
    sensor = int(model["sensor_dim"])
    hidden = int(model["hidden_dim"])
    message = int(model["message_dim"])
    meta = int(model.get("meta_dim", 4))
    sensor_embed = int(model["sensor_embed_dim"])
    msg_embed = int(model["msg_embed_dim"])
    depth = int(model["state_depth"])
    roles = int(model["role_count"])
    primary = max(hidden + sensor_embed + 2 * msg_embed + 2, hidden, roles, hidden + roles)
    mailbox = 5 * msg_embed + batch * max(message + meta, msg_embed) + batch * msg_embed
    secondary = max(2 * sensor + sensor_embed, mailbox, 2 * hidden * (2 if depth > 2 else 1))
    return _align4(primary) + _align4(secondary)


def _compile_and_run(
    tmp_path: Path,
    cfg: dict,
    batch: int,
    *,
    one_layer_map_reduce: bool = False,
) -> tuple[list[str], Path]:
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required for CMSIS message-batch parity")
    variant = tmp_path / f"batch_{batch}_one_layer_{int(one_layer_map_reduce)}"
    variant.mkdir()
    (variant / "arm_nnsupportfunctions.h").write_text(CMSIS_STUB, encoding="utf-8")
    header = variant / "weights_autorole.h"
    export_model_header(cfg, None, header)
    harness = variant / "batch_golden.cpp"
    binary = variant / "batch_golden"
    harness.write_text(HARNESS, encoding="utf-8")
    model = cfg["model"]
    definitions = {
        "AUTOROLE_SENSOR_DIM": model["sensor_dim"],
        "AUTOROLE_HIDDEN_DIM": model["hidden_dim"],
        "AUTOROLE_MESSAGE_DIM": model["message_dim"],
        "AUTOROLE_TASK_DIM": model["task_dim"],
        "AUTOROLE_META_DIM": model["meta_dim"],
        "AUTOROLE_SENSOR_EMBED_DIM": model["sensor_embed_dim"],
        "AUTOROLE_MSG_EMBED_DIM": model["msg_embed_dim"],
        "AUTOROLE_STATE_DEPTH": model["state_depth"],
        "AUTOROLE_ROLE_COUNT": model["role_count"],
        "AUTOROLE_USE_CMSIS_NN": 1,
        "AUTOROLE_CMSIS_OUTPUT_TILE": 4,
        "AUTOROLE_CMSIS_MESSAGE_BATCH": batch,
        "AUTOROLE_RUNTIME_PROFILE": 1,
        "AUTOROLE_RUNTIME_PROFILE_ONE_LAYER_MAP_REDUCE": int(one_layer_map_reduce),
    }
    command = [compiler, "-std=c++17", f"-I{variant}", f"-I{ROOT / 'firmware/nrf52840/include'}"]
    command.extend(f"-D{name}={value}" for name, value in definitions.items())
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
    lines = subprocess.run([str(binary)], check=True, capture_output=True, text=True).stdout.splitlines()
    return lines, header


def _assert_reference(lines: list[str], header: Path) -> None:
    reference = IntegerAutoRoleReference.from_header(header)
    state = reference.initial_state()
    slots = reference.empty_slots()
    for slot_index in range(5):
        slots[slot_index].age = slot_index
        slots[slot_index].valid = True
        slots[slot_index].payload[:] = np.array(
            [slot_index * 19 + d * 11 - 61 for d in range(reference.message_dim)],
            dtype=np.int8,
        )
    for step, line in enumerate(lines[1:]):
        if step == 1:
            slots[1].valid = False
        if step == 2:
            slots[4].valid = False
        for slot in slots:
            if slot.valid:
                slot.age += 1
                if slot.age > 10:
                    slot.valid = False
        active = [slot for slot in slots if slot.valid]
        slots = active + reference.empty_slots()[: len(slots) - len(active)]
        sensor = np.array(
            [step * 17 + d * 9 - 31 for d in range(reference.sensor_dim)], dtype=np.int8
        )
        mask = np.array(
            [(step + d) % 3 != 0 for d in range(reference.sensor_dim)], dtype=np.uint8
        )
        state = reference.step(state, sensor, mask, slots)
        cpp_step, cpp_role, hidden, latent, outgoing, task = line.split("|")
        assert int(cpp_step) == step
        assert int(cpp_role) == state.role
        np.testing.assert_array_equal(np.fromstring(hidden, sep=",", dtype=np.int8), state.hidden)
        np.testing.assert_array_equal(np.fromstring(latent, sep=",", dtype=np.int8), state.role_latent)
        np.testing.assert_array_equal(np.fromstring(outgoing, sep=",", dtype=np.int8), state.outgoing)
        np.testing.assert_array_equal(np.fromstring(task, sep=",", dtype=np.int8), state.task_logits)


@pytest.mark.parametrize("config_path", ["configs/default.yaml", "configs/qat_q7_smoke.yaml"])
def test_cmsis_message_batch_two_is_bit_exact_for_legacy_and_continuous(
    tmp_path: Path, config_path: str
) -> None:
    cfg = deepcopy(load_config(config_path))
    cfg["model"].update(
        hidden_dim=8,
        sensor_embed_dim=8,
        msg_embed_dim=8,
        message_dim=4,
        state_depth=3,
    )
    batch_one, header = _compile_and_run(tmp_path, cfg, 1)
    batch_two, _ = _compile_and_run(tmp_path, cfg, 2)

    assert batch_one[1:] == batch_two[1:]
    _assert_reference(batch_two, header)
    model = cfg["model"]
    assert batch_one[0] == f"W|{_expected_workspace(model, 1)}|16|{_expected_workspace(model, 1) + 16}"
    assert batch_two[0] == f"W|{_expected_workspace(model, 2)}|32|{_expected_workspace(model, 2) + 32}"


def test_profile_only_one_layer_mean_sum_is_batch_exact_and_structurally_distinct(
    tmp_path: Path,
) -> None:
    cfg = deepcopy(load_config("configs/qat_q7_smoke.yaml"))
    cfg["model"].update(
        hidden_dim=8,
        sensor_embed_dim=8,
        msg_embed_dim=8,
        message_dim=4,
        state_depth=3,
    )

    row_wise, _ = _compile_and_run(
        tmp_path, cfg, 1, one_layer_map_reduce=True
    )
    grouped, _ = _compile_and_run(
        tmp_path, cfg, 2, one_layer_map_reduce=True
    )
    historical, _ = _compile_and_run(tmp_path, cfg, 1)

    assert row_wise[1:] == grouped[1:]
    assert row_wise[1:] != historical[1:]
