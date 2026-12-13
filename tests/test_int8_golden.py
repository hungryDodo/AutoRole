from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from autorole.export.integer_reference import IntegerAutoRoleReference
from autorole.export.int8_export import export_model_header
from autorole.graph.mailbox import Mailbox
from autorole.utils.config import load_config


ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "firmware/nrf52840/generated/weights_autorole.h"


@pytest.mark.parametrize("relu", [False, True])
def test_dense_rounds_signed_ties_away_before_saturation(relu):
    model = IntegerAutoRoleReference.from_header(HEADER)
    values = [-128, -65, -64, -63, 0, 63, 64, 65, 127]
    model.arrays["autorole_tie_weight"] = np.array(values * 3, dtype=np.int8)
    model.arrays["autorole_tie_bias"] = np.repeat(np.array([-128, 0, 127], dtype=np.int8), len(values))
    expected = []
    for bias in [-128, 0, 127]:
        for x in values:
            acc = x + bias * 128
            q = (1 if acc >= 0 else -1) * ((abs(acc) + 64) // 128)
            expected.append(min(127, max(0 if relu else -128, q)))
    np.testing.assert_array_equal(model._dense(np.array([1]), "tie", len(expected), relu), expected)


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
  for (int slot = 0; slot < 3; ++slot) {
    for (int i = 0; i < AUTOROLE_MESSAGE_DIM; ++i) {
      const int raw = slot * 19 + i * 13 - 40;
      payload[i] = static_cast<int8_t>(((raw + 128) & 255) - 128);
    }
    mailbox_update(&mailbox, static_cast<uint16_t>(7 + slot), 1, payload);
  }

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


def _int8_pattern(values: list[int]) -> np.ndarray:
    wide = np.asarray(values, dtype=np.int64)
    return (((wide + 128) % 256) - 128).astype(np.int8)


def _run_cpp_golden(tmp_path: Path, header_dir: Path, definitions=()) -> list[str]:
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
            f"-I{header_dir}",
            *definitions,
            str(harness),
            str(ROOT / "firmware/nrf52840/src/dense_q7.cpp"),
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
    return subprocess.run(
        [str(binary)], check=True, capture_output=True, text=True
    ).stdout.strip().splitlines()


def _assert_golden_lines(cpp_lines: list[str], reference: IntegerAutoRoleReference) -> None:
    state = reference.initial_state()
    slots = reference.empty_slots()
    for slot_index in range(3):
        slots[slot_index].payload[:] = _int8_pattern(
            [slot_index * 19 + i * 13 - 40 for i in range(reference.message_dim)]
        )
        slots[slot_index].valid = True

    assert len(cpp_lines) == 3
    for step, line in enumerate(cpp_lines):
        for slot in slots:
            if slot.valid:
                slot.age += 1
            if slot.age > 4:
                slot.valid = False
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


def test_python_integer_reference_matches_cpp_golden(tmp_path):
    cpp_lines = _run_cpp_golden(tmp_path, ROOT / "firmware/nrf52840/generated")
    _assert_golden_lines(cpp_lines, IntegerAutoRoleReference.from_header(HEADER))


def test_canonical_mailbox_arrival_order_has_identical_integer_outputs(tmp_path):
    """Sender-ordered slots make the deployed neural input arrival-order invariant."""
    reference = IntegerAutoRoleReference.from_header(HEADER)
    if reference.max_neighbors < 2:
        pytest.skip("golden header needs two mailbox slots")
    first = Mailbox(1, reference.max_neighbors, reference.message_dim, ttl=4)
    second = Mailbox(1, reference.max_neighbors, reference.message_dim, ttl=4)
    payload_one = _int8_pattern([9 + index * 3 for index in range(reference.message_dim)])
    payload_two = _int8_pattern([-37 + index * 5 for index in range(reference.message_dim)])
    for mailbox, deliveries in (
        (first, ((2, payload_two), (1, payload_one))),
        (second, ((1, payload_one), (2, payload_two))),
    ):
        for sender, payload in deliveries:
            assert mailbox.accept(0, sender=sender, sequence=7, payload=payload)
        assert mailbox.state.sender[0, :2].tolist() == [1, 2]

    def slots(mailbox: Mailbox):
        converted = reference.empty_slots()
        for index, slot in enumerate(converted):
            slot.payload[:] = mailbox.state.payload[0, index].astype(np.int8)
            slot.age = int(mailbox.state.age[0, index])
            slot.valid = bool(mailbox.state.valid[0, index])
        return converted

    sensor = _int8_pattern([index * 7 - 24 for index in range(reference.sensor_dim)])
    mask = np.ones(reference.sensor_dim, dtype=np.uint8)
    left = reference.step(reference.initial_state(), sensor, mask, slots(first))
    right = reference.step(reference.initial_state(), sensor, mask, slots(second))
    np.testing.assert_array_equal(left.hidden, right.hidden)
    np.testing.assert_array_equal(left.role_latent, right.role_latent)
    np.testing.assert_array_equal(left.outgoing, right.outgoing)
    np.testing.assert_array_equal(left.task_logits, right.task_logits)
    np.testing.assert_array_equal(left.action.gates, right.action.gates)

    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required for the deployed canonical-order golden")
    harness = tmp_path / "canonical_arrival.cpp"
    binary = tmp_path / "canonical_arrival"
    harness.write_text(
        r'''
#include <string.h>
#include "int8_nn.h"
#include "mailbox.h"
int main() {
  Mailbox first, second;
  AutoRoleState left, right;
  int8_t one[AUTOROLE_MESSAGE_DIM] = {};
  int8_t two[AUTOROLE_MESSAGE_DIM] = {};
  int8_t sensor[AUTOROLE_SENSOR_DIM] = {};
  uint8_t mask[AUTOROLE_SENSOR_DIM];
  for (int i = 0; i < AUTOROLE_MESSAGE_DIM; ++i) { one[i] = 9 + i * 3; two[i] = -37 + i * 5; }
  for (int i = 0; i < AUTOROLE_SENSOR_DIM; ++i) { sensor[i] = i * 7 - 24; mask[i] = 1; }
  mailbox_init(&first); mailbox_init(&second);
  if (!mailbox_update(&first, 2U, 7U, two) || !mailbox_update(&first, 1U, 7U, one)) return 1;
  if (!mailbox_update(&second, 1U, 7U, one) || !mailbox_update(&second, 2U, 7U, two)) return 2;
  if (memcmp(&first, &second, sizeof(Mailbox)) != 0) return 3;
  autorole_init(&left); autorole_init(&right);
  autorole_step(&left, sensor, mask, &first); autorole_step(&right, sensor, mask, &second);
  return memcmp(left.hidden, right.hidden, AUTOROLE_HIDDEN_DIM) ||
         memcmp(left.role_latent, right.role_latent, AUTOROLE_ROLE_COUNT) ||
         memcmp(left.outgoing, right.outgoing, AUTOROLE_MESSAGE_DIM) ||
         memcmp(left.task_logits, right.task_logits, AUTOROLE_TASK_DIM) ||
         memcmp(&left.action, &right.action, sizeof(RoleLatentAction));
}
''',
        encoding="utf-8",
    )
    subprocess.run(
        [
            compiler, "-std=c++17", f"-I{ROOT / 'firmware/nrf52840/include'}",
            f"-I{ROOT / 'firmware/nrf52840/generated'}", str(harness),
            str(ROOT / "firmware/nrf52840/src/dense_q7.cpp"),
            str(ROOT / "firmware/nrf52840/src/int8_nn.cpp"),
            str(ROOT / "firmware/nrf52840/src/mailbox.cpp"),
            str(ROOT / "firmware/nrf52840/src/roles.cpp"), "-o", str(binary),
        ], check=True, capture_output=True, text=True,
    )
    subprocess.run([str(binary)], check=True, capture_output=True, text=True)


def test_cpp_build_rejects_dimension_macro_that_disagrees_with_export(tmp_path):
    with pytest.raises(subprocess.CalledProcessError):
        _run_cpp_golden(
            tmp_path,
            ROOT / "firmware/nrf52840/generated",
            definitions=("-DAUTOROLE_SENSOR_DIM=3",),
        )


def test_cpp_build_rejects_mailbox_slot_count_that_disagrees_with_export(tmp_path):
    cfg = deepcopy(load_config("configs/qat_q7_smoke.yaml"))
    cfg["hardware"]["max_mailbox_neighbors"] = 4
    header = tmp_path / "weights_autorole.h"
    export_model_header(cfg, None, header)
    with pytest.raises(subprocess.CalledProcessError):
        _run_cpp_golden(
            tmp_path,
            tmp_path,
            definitions=("-DAUTOROLE_MAX_NEIGHBORS=5",),
        )


def test_depth_three_integer_reference_matches_cpp_golden(tmp_path):
    cfg = deepcopy(load_config("configs/default.yaml"))
    cfg["model"].update(
        {
            "hidden_dim": 8,
            "sensor_embed_dim": 8,
            "msg_embed_dim": 8,
            "message_dim": 4,
            "state_depth": 3,
        }
    )
    header = tmp_path / "weights_autorole.h"
    export_model_header(cfg, None, header)
    model = cfg["model"]
    definitions = [
        f"-DAUTOROLE_SENSOR_DIM={model['sensor_dim']}",
        f"-DAUTOROLE_HIDDEN_DIM={model['hidden_dim']}",
        f"-DAUTOROLE_MESSAGE_DIM={model['message_dim']}",
        f"-DAUTOROLE_TASK_DIM={model['task_dim']}",
        f"-DAUTOROLE_META_DIM={model['meta_dim']}",
        f"-DAUTOROLE_SENSOR_EMBED_DIM={model['sensor_embed_dim']}",
        f"-DAUTOROLE_MSG_EMBED_DIM={model['msg_embed_dim']}",
        f"-DAUTOROLE_STATE_DEPTH={model['state_depth']}",
        f"-DAUTOROLE_ROLE_COUNT={model['role_count']}",
    ]
    cpp_lines = _run_cpp_golden(tmp_path, tmp_path, definitions)
    _assert_golden_lines(cpp_lines, IntegerAutoRoleReference.from_header(header))


@pytest.mark.parametrize("message_dim", [4, 12])
@pytest.mark.parametrize("task_output_scale_log2", [0, 1])
def test_continuous_q7_integer_reference_matches_cpp_golden(
    tmp_path, task_output_scale_log2, message_dim
):
    cfg = deepcopy(load_config("configs/qat_q7_smoke.yaml"))
    cfg["model"]["quantization"][
        "task_output_scale_log2"
    ] = task_output_scale_log2
    cfg["model"].update(
        {
            "hidden_dim": 8,
            "sensor_embed_dim": 8,
            "msg_embed_dim": 8,
            "message_dim": message_dim,
            "state_depth": 3,
        }
    )
    header = tmp_path / "weights_autorole.h"
    export_model_header(cfg, None, header)
    model = cfg["model"]
    definitions = [
        f"-DAUTOROLE_SENSOR_DIM={model['sensor_dim']}",
        f"-DAUTOROLE_HIDDEN_DIM={model['hidden_dim']}",
        f"-DAUTOROLE_MESSAGE_DIM={model['message_dim']}",
        f"-DAUTOROLE_TASK_DIM={model['task_dim']}",
        f"-DAUTOROLE_META_DIM={model['meta_dim']}",
        f"-DAUTOROLE_SENSOR_EMBED_DIM={model['sensor_embed_dim']}",
        f"-DAUTOROLE_MSG_EMBED_DIM={model['msg_embed_dim']}",
        f"-DAUTOROLE_STATE_DEPTH={model['state_depth']}",
        f"-DAUTOROLE_ROLE_COUNT={model['role_count']}",
    ]

    cpp_lines = _run_cpp_golden(tmp_path, tmp_path, definitions)
    reference = IntegerAutoRoleReference.from_header(header)
    assert reference.continuous_role_message
    assert reference.task_output_scale_log2 == task_output_scale_log2
    assert reference.quantization_contract == (
        "continuous_q7_task_scale_v3"
        if task_output_scale_log2
        else "continuous_q7_v2"
    )
    _assert_golden_lines(cpp_lines, reference)
