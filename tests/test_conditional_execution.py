from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from autorole.data.types import NormalizationStats
from autorole.export.deploy_graph import lower_autorole_cell
from autorole.export.int8_export import export_model_header
from autorole.export.integer_reference import IntegerAutoRoleReference
from autorole.hardware.capacity_estimates import (
    deployment_config_sha256,
    deployment_role_contract,
    estimate_candidate,
)
from autorole.hardware.capacity_space import shape_from_config
from autorole.models.cell import AutoRoleCell
from autorole.models.conditional_execution import ConditionalHeadExecution
from autorole.train.losses import conditional_expected_task_loss
from autorole.train.checkpoints import chain_fingerprint
from autorole.train.staged_training import stage_config_for_data
from autorole.utils.config import load_config


ROOT = Path(__file__).resolve().parents[1]


CPP_HARNESS = r"""
#include <stdint.h>
#include <stdio.h>

#include "int8_nn.h"
#include "mailbox.h"

static void print_vec(const int8_t* values, int count) {
  for (int index = 0; index < count; ++index) {
    if (index) printf(",");
    printf("%d", static_cast<int>(values[index]));
  }
}

int main() {
  AutoRoleState state;
  Mailbox mailbox;
  autorole_init(&state);
  mailbox_init(&mailbox);
  autorole_reset_head_execution_counters();

  int8_t sensor[AUTOROLE_SENSOR_DIM] = {};
  uint8_t mask[AUTOROLE_SENSOR_DIM];
  for (int index = 0; index < AUTOROLE_SENSOR_DIM; ++index) mask[index] = 1;
  for (int step = 0; step < AUTOROLE_TEST_STEPS; ++step) {
    autorole_step(&state, sensor, mask, &mailbox);
  }
  const AutoRoleHeadExecutionCounters counters = autorole_head_execution_counters();

  print_vec(state.outgoing, AUTOROLE_MESSAGE_DIM);
  printf("|");
  print_vec(state.task_logits, AUTOROLE_TASK_DIM);
  printf("|%u,%u,%u,%u,%u,%u,%u,%u\n",
         static_cast<unsigned int>(counters.message_head_calls),
         static_cast<unsigned int>(counters.task_head_calls),
         static_cast<unsigned int>(counters.message_head_skips),
         static_cast<unsigned int>(counters.task_head_skips),
         static_cast<unsigned int>(state.message_head_active),
         static_cast<unsigned int>(state.task_head_active),
         static_cast<unsigned int>(state.message_head_credit_q8),
         static_cast<unsigned int>(state.task_head_credit_q8));
  return 0;
}
"""


def _cfg(mode: str, *, qat: bool = True) -> dict:
    path = "configs/qat_q7_smoke.yaml" if qat else "configs/continuous_role_smoke.yaml"
    cfg = deepcopy(load_config(path))
    if mode != "absent":
        cfg["model"]["conditional_head_execution"] = {
            "mode": mode,
            "credit_denominator_q8": 255,
            "message_off_output": "retain_previous",
            "task_off_output": "retain_previous",
        }
    return cfg


def _force_head_gates(
    model: AutoRoleCell, *, active: bool | None = None, gate_q8: int | None = None
) -> None:
    if gate_q8 is None:
        gate_q8 = 255 if active else 0
    role_bias = (int(gate_q8) - 128) / 128.0
    with torch.no_grad():
        model.role_head.weight.zero_()
        model.role_head.bias.zero_()
        model.role_head.bias[3] = role_bias
        model.role_head.bias[4] = role_bias
        model.msg_head.weight.zero_()
        model.msg_head.bias.fill_(0.5)
        model.task_head.weight.zero_()
        model.task_head.bias.fill_(0.5)


def _forward(model: AutoRoleCell, *, rows: int = 2):
    cfg_slots = 6
    sensor = torch.zeros(1, rows, model.sensor_dim)
    mask = torch.ones_like(sensor)
    hidden = torch.zeros(1, rows, model.hidden_dim)
    messages = torch.zeros(1, rows, cfg_slots, model.message_dim)
    metadata = torch.zeros(1, rows, cfg_slots, model.meta_dim)
    return model.forward_step(sensor, mask, hidden, messages, metadata)


def test_scheduled_duty_cycle_skips_real_python_head_calls_and_marks_invalid():
    model = AutoRoleCell(_cfg("scheduled_duty_cycle")).eval()
    _force_head_gates(model, active=False)

    _, role, outgoing, task = _forward(model)

    assert torch.all(model.decode_role(role).message == 0)
    assert torch.all(model.decode_role(role).task == 0)
    assert torch.count_nonzero(outgoing) == 0
    assert torch.count_nonzero(task) == 0
    assert model.head_execution_counters() == {
        "message_head_calls": 0,
        "task_head_calls": 0,
        "message_head_rows": 0,
        "task_head_rows": 0,
        "message_head_skips": 2,
        "task_head_skips": 2,
    }
    validity = model.head_execution_validity()
    assert not validity["message_head"].any()
    assert not validity["task_head"].any()


def test_enabled_gates_execute_heads_and_training_keeps_heads_differentiable():
    model = AutoRoleCell(_cfg("scheduled_duty_cycle")).eval()
    _force_head_gates(model, active=True)

    _, _, outgoing, task = _forward(model)

    assert torch.count_nonzero(outgoing) == outgoing.numel()
    assert torch.count_nonzero(task) == task.numel()
    assert model.head_execution_counters()["message_head_calls"] == 1
    assert model.head_execution_counters()["task_head_calls"] == 1
    assert model.head_execution_counters()["message_head_rows"] == 2
    assert model.head_execution_counters()["task_head_rows"] == 2
    assert model.head_execution_validity()["message_head"].all()
    assert model.head_execution_validity()["task_head"].all()

    model.reset_head_execution_counters()
    model.train()
    _force_head_gates(model, active=False)
    _, _, training_message, training_task = _forward(model)
    assert torch.count_nonzero(training_message) == training_message.numel()
    assert torch.count_nonzero(training_task) == training_task.numel()
    assert model.head_execution_counters()["message_head_calls"] == 1
    assert model.head_execution_counters()["task_head_calls"] == 1


def test_midpoint_gate_alternates_and_retains_cached_outputs():
    model = AutoRoleCell(_cfg("scheduled_duty_cycle")).eval()
    _force_head_gates(model, gate_q8=128)

    first = _forward(model, rows=1)
    second = _forward(model, rows=1)
    third = _forward(model, rows=1)

    assert torch.count_nonzero(first[2]) == 0
    assert torch.count_nonzero(first[3]) == 0
    assert torch.count_nonzero(second[2]) == second[2].numel()
    assert torch.count_nonzero(second[3]) == second[3].numel()
    torch.testing.assert_close(third[2], second[2])
    torch.testing.assert_close(third[3], second[3])
    assert not model.head_execution_validity()["message_head"].any()
    assert not model.head_execution_validity()["task_head"].any()
    assert model.head_execution_counters()["message_head_calls"] == 1
    assert model.head_execution_counters()["message_head_skips"] == 2


def test_conditional_execution_rejects_non_qat_float_model():
    with pytest.raises(ValueError, match="requires a QAT-Q7 model"):
        AutoRoleCell(_cfg("scheduled_duty_cycle", qat=False))


def test_expected_task_loss_gives_gate_quality_credit():
    target = torch.zeros((1, 1), dtype=torch.long)
    gate = torch.tensor([[0.5]], requires_grad=True)
    correct = torch.tensor([[[6.0, -6.0]]])
    loss = conditional_expected_task_loss(
        correct,
        target,
        gate,
        mode="classification",
        abstain_penalty=1.0,
    )
    loss.backward()
    assert gate.grad.item() < 0

    gate = torch.tensor([[0.5]], requires_grad=True)
    wrong = torch.tensor([[[-6.0, 6.0]]])
    loss = conditional_expected_task_loss(
        wrong,
        target,
        gate,
        mode="classification",
        abstain_penalty=1.0,
    )
    loss.backward()
    assert gate.grad.item() > 0


def test_stage_chain_activates_conditional_schedule_only_for_qat():
    cfg = _cfg("scheduled_duty_cycle")
    data = SimpleNamespace(
        node_ids=["a", "b"],
        x=np.zeros((4, 2, cfg["model"]["sensor_dim"])),
        normalization=NormalizationStats(
            mean=np.zeros(cfg["model"]["sensor_dim"]),
            std=np.ones(cfg["model"]["sensor_dim"]),
            channel_names=[
                f"sensor_{index}" for index in range(cfg["model"]["sensor_dim"])
            ],
            contract={"method": "fixture", "fit_split": "train_only"},
        ),
    )
    student = stage_config_for_data(cfg, data, "labelled_event_detection", "student")
    qat = stage_config_for_data(cfg, data, "labelled_event_detection", "qat")

    assert student["model"]["conditional_head_execution"]["mode"] == "disabled"
    assert student["model"]["conditional_head_execution"][
        "credit_denominator_q8"
    ] == 255
    assert qat["model"]["conditional_head_execution"]["mode"] == (
        "scheduled_duty_cycle"
    )
    assert chain_fingerprint(student, task="x", seed=7) == chain_fingerprint(
        qat, task="x", seed=7
    )


def test_absent_config_is_disabled_and_rejects_legacy_opt_in(tmp_path):
    absent_cfg = _cfg("absent", qat=False)
    model = AutoRoleCell(absent_cfg).eval()
    _force_head_gates(model, active=False)

    _, _, outgoing, task = _forward(model)

    assert model.conditional_head_execution == ConditionalHeadExecution.disabled()
    assert torch.count_nonzero(outgoing) == outgoing.numel()
    assert torch.count_nonzero(task) == task.numel()
    assert model.head_execution_counters()["message_head_calls"] == 1
    assert model.head_execution_counters()["task_head_calls"] == 1
    header = tmp_path / "weights_autorole.h"
    export_model_header(absent_cfg, None, header)
    text = header.read_text(encoding="utf-8")
    assert "#define AUTOROLE_CONDITIONAL_HEAD_EXECUTION 0" in text
    assert (
        "#define AUTOROLE_CONDITIONAL_HEAD_EXECUTION_MODE_SCHEDULED_DUTY_CYCLE 0"
        in text
    )

    legacy = deepcopy(load_config("configs/default.yaml"))
    legacy["model"]["conditional_head_execution"] = {"mode": "scheduled_duty_cycle"}
    with pytest.raises(ValueError, match="continuous role mode"):
        AutoRoleCell(legacy)


def test_conditional_contract_changes_identity_and_reports_worst_best_case_macs():
    absent = _cfg("absent")
    explicit_disabled = _cfg("disabled")
    enabled = _cfg("scheduled_duty_cycle")
    shape = shape_from_config(enabled)

    assert deployment_config_sha256(absent) == deployment_config_sha256(explicit_disabled)
    assert "conditional_head_execution" not in deployment_role_contract(absent)
    assert deployment_config_sha256(enabled) != deployment_config_sha256(absent)
    assert deployment_role_contract(enabled)["conditional_head_execution"] == {
        "mode": "scheduled_duty_cycle",
        "credit_denominator_q8": 255,
        "message_off_output": "retain_previous",
        "task_off_output": "retain_previous",
    }

    graph_args = {
        "cmsis_output_tile": 16,
        "cmsis_message_batch": 1,
        "use_cmsis_nn": False,
    }
    absent_graph = lower_autorole_cell(absent, shape_from_config(absent), **graph_args)
    disabled_graph = lower_autorole_cell(
        explicit_disabled, shape_from_config(explicit_disabled), **graph_args
    )
    enabled_graph = lower_autorole_cell(enabled, shape, **graph_args)
    assert absent_graph.graph_hash == disabled_graph.graph_hash
    assert enabled_graph.graph_hash != absent_graph.graph_hash
    operations = {operation.name: operation for operation in enabled_graph.ops}
    assert operations["message_head"].predicate == (
        "message_credit_q8+message_gate_q8>=255"
    )
    assert operations["task_head"].predicate == "task_credit_q8+task_gate_q8>=255"
    assert operations["message_head"].attrs["off_output"] == "retain_previous"
    assert operations["task_head"].attrs["off_output"] == "retain_previous"

    estimates = estimate_candidate(
        enabled,
        shape,
        cmsis_output_tile=16,
        cmsis_message_batch=1,
        use_cmsis_nn=False,
        inference_stride=1,
        communication_rounds=1,
    )
    assert estimates["conditional_message_head_macs"] == 8 * (16 + 5)
    assert estimates["conditional_task_head_macs"] == 2 * 16
    assert estimates["conditional_head_macs_saved_both_skipped"] == 200
    assert estimates["macs_per_inference_both_heads_skipped"] == (
        estimates["macs_per_inference"] - 200
    )


def test_integer_reference_rejects_inconsistent_conditional_mode_macro(tmp_path):
    _, header = _export_fixture(tmp_path, "scheduled_duty_cycle", active=False)
    text = header.read_text(encoding="utf-8").replace(
        "#define AUTOROLE_CONDITIONAL_HEAD_EXECUTION_MODE_SCHEDULED_DUTY_CYCLE 1",
        "#define AUTOROLE_CONDITIONAL_HEAD_EXECUTION_MODE_SCHEDULED_DUTY_CYCLE 0",
    )
    header.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match="enable and mode macros disagree"):
        IntegerAutoRoleReference.from_header(header)


def _export_fixture(
    tmp_path: Path, mode: str, *, active: bool | None = None, gate_q8: int | None = None
):
    cfg = _cfg(mode)
    model = AutoRoleCell(cfg)
    _force_head_gates(model, active=active, gate_q8=gate_q8)
    checkpoint = tmp_path / "model.pt"
    torch.save({"model": model.state_dict(), "cfg": cfg}, checkpoint)
    header = tmp_path / "weights_autorole.h"
    export_model_header(cfg, checkpoint, header)
    return cfg, header


def _cpp_result(
    tmp_path: Path, cfg: dict, *, steps: int = 1
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required for C++ conditional-execution parity")
    harness = tmp_path / "conditional.cpp"
    binary = tmp_path / "conditional"
    harness.write_text(CPP_HARNESS, encoding="utf-8")
    model = cfg["model"]
    definitions = [
        "-DAUTOROLE_HEAD_EXECUTION_COUNTERS=1",
        f"-DAUTOROLE_TEST_STEPS={steps}",
        *[
            f"-D{name}={value}"
            for name, value in {
                "AUTOROLE_SENSOR_DIM": model["sensor_dim"],
                "AUTOROLE_HIDDEN_DIM": model["hidden_dim"],
                "AUTOROLE_MESSAGE_DIM": model["message_dim"],
                "AUTOROLE_TASK_DIM": model["task_dim"],
                "AUTOROLE_META_DIM": model.get("meta_dim", 4),
                "AUTOROLE_SENSOR_EMBED_DIM": model.get("sensor_embed_dim", 16),
                "AUTOROLE_MSG_EMBED_DIM": model.get("msg_embed_dim", 16),
                "AUTOROLE_STATE_DEPTH": model.get("state_depth", 2),
                "AUTOROLE_ROLE_COUNT": model["role_count"],
            }.items()
        ],
    ]
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            f"-I{ROOT / 'firmware/nrf52840/include'}",
            f"-I{tmp_path}",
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
    line = subprocess.run(
        [str(binary)], check=True, capture_output=True, text=True
    ).stdout.strip()
    message, task, counters = line.split("|")
    return (
        np.fromstring(message, sep=",", dtype=np.int16).astype(np.int8),
        np.fromstring(task, sep=",", dtype=np.int16).astype(np.int8),
        [int(value) for value in counters.split(",")],
    )


@pytest.mark.parametrize(
        ("mode", "active", "expected_counters"),
    [
        ("scheduled_duty_cycle", False, [0, 0, 1, 1, 0, 0, 0, 0]),
        ("scheduled_duty_cycle", True, [1, 1, 0, 0, 1, 1, 0, 0]),
        ("disabled", False, [1, 1, 0, 0, 1, 1, 0, 0]),
    ],
)
def test_export_integer_and_cpp_share_conditional_contract(
    tmp_path, mode, active, expected_counters
):
    cfg, header = _export_fixture(tmp_path, mode, active=active)
    text = header.read_text(encoding="utf-8")
    assert f"#define AUTOROLE_CONDITIONAL_HEAD_EXECUTION {int(mode != 'disabled')}" in text
    assert "#define AUTOROLE_HEAD_CREDIT_DENOMINATOR_Q8 255" in text
    assert "#define AUTOROLE_MESSAGE_HEAD_OFF_RETAIN_PREVIOUS 1" in text
    assert "#define AUTOROLE_TASK_HEAD_OFF_RETAIN_PREVIOUS 1" in text

    reference = IntegerAutoRoleReference.from_header(header)
    state = reference.step(
        reference.initial_state(),
        np.zeros(reference.sensor_dim, dtype=np.int8),
        np.ones(reference.sensor_dim, dtype=np.uint8),
        reference.empty_slots(),
    )
    cpp_message, cpp_task, cpp_counters = _cpp_result(tmp_path, cfg)

    np.testing.assert_array_equal(cpp_message, state.outgoing)
    np.testing.assert_array_equal(cpp_task, state.task_logits)
    assert cpp_counters == expected_counters
    assert reference.head_execution_counters()["message_head_calls"] == expected_counters[0]
    assert reference.head_execution_counters()["task_head_calls"] == expected_counters[1]
    assert int(state.message_head_active) == expected_counters[4]
    assert int(state.task_head_active) == expected_counters[5]
    if not active and mode == "scheduled_duty_cycle":
        assert np.count_nonzero(state.outgoing) == 0
        assert np.count_nonzero(state.task_logits) == 0


def test_export_integer_and_cpp_share_midpoint_credit_and_retained_outputs(tmp_path):
    cfg, header = _export_fixture(
        tmp_path, "scheduled_duty_cycle", gate_q8=128
    )
    reference = IntegerAutoRoleReference.from_header(header)
    state = reference.initial_state()
    for _ in range(3):
        state = reference.step(
            state,
            np.zeros(reference.sensor_dim, dtype=np.int8),
            np.ones(reference.sensor_dim, dtype=np.uint8),
            reference.empty_slots(),
        )
    cpp_message, cpp_task, cpp_counters = _cpp_result(tmp_path, cfg, steps=3)

    np.testing.assert_array_equal(cpp_message, state.outgoing)
    np.testing.assert_array_equal(cpp_task, state.task_logits)
    assert np.count_nonzero(state.outgoing) == state.outgoing.size
    assert np.count_nonzero(state.task_logits) == state.task_logits.size
    assert cpp_counters == [1, 1, 2, 2, 0, 0, 129, 129]
    assert state.message_head_credit_q8 == 129
    assert state.task_head_credit_q8 == 129
