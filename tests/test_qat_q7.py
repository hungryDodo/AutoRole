from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from autorole.export.int8_export import export_model_header
from autorole.export.integer_reference import IntegerAutoRoleReference
from autorole.models.cell import AutoRoleCell
from autorole.models.quant import fake_quant_q7, firmware_mailbox_metadata
from autorole.utils.config import load_config


def _to_int8(tensor: torch.Tensor) -> np.ndarray:
    values = tensor.detach().cpu().numpy() * 128.0
    rounded = np.copysign(np.floor(np.abs(values) + 0.5), values)
    return np.clip(rounded, -128, 127).astype(np.int8)


def test_q7_fake_quant_forward_and_gradient():
    values = torch.tensor([-1.1, -0.5 / 128, 0.5 / 128, 1.1], requires_grad=True)
    quantized = fake_quant_q7(values)
    torch.testing.assert_close(
        quantized,
        torch.tensor([-1.0, -1.0 / 128, 1.0 / 128, 127.0 / 128]),
        rtol=0,
        atol=0,
    )
    quantized.sum().backward()
    torch.testing.assert_close(values.grad, torch.ones_like(values))


def test_firmware_metadata_uses_six_slots_and_q7_constants():
    metadata = firmware_mailbox_metadata(1, 2, 6, 4, valid_slots=4)
    torch.testing.assert_close(metadata[..., :4, 0], torch.full((1, 2, 4), 127 / 128))
    assert torch.count_nonzero(metadata[..., 4:, 0]) == 0
    torch.testing.assert_close(metadata[..., 2], torch.full((1, 2, 6), 127 / 128))
    torch.testing.assert_close(
        metadata[0, 0, :, 3],
        torch.tensor([(index + 1) * 127 // 6 / 128 for index in range(6)]),
    )


@pytest.mark.parametrize("state_depth", [2, 3, 4])
@pytest.mark.parametrize("task_output_scale_log2", [0, 1])
def test_qat_q7_forward_matches_integer_reference(
    tmp_path, state_depth, task_output_scale_log2
):
    cfg = deepcopy(load_config("configs/qat_q7_smoke.yaml"))
    cfg["hardware"]["max_mailbox_neighbors"] = 6
    cfg["model"]["state_depth"] = state_depth
    cfg["model"]["quantization"][
        "task_output_scale_log2"
    ] = task_output_scale_log2
    header = tmp_path / "weights.h"
    export_model_header(cfg, None, header)
    reference = IntegerAutoRoleReference.from_header(header, max_neighbors=6)
    assert reference.state_depth == state_depth
    assert reference.continuous_role_message

    torch.manual_seed(int(cfg["seed"]))
    model = AutoRoleCell(cfg).eval()
    state = reference.initial_state()
    slots = reference.empty_slots()
    slots[0].payload[:] = np.array(
        [index * 13 - 40 for index in range(reference.message_dim)], dtype=np.int8
    )
    slots[0].valid = True
    slots[0].age = 1
    sensor = np.array([-24, -17, -10], dtype=np.int8)
    mask = np.array([1, 0, 1], dtype=np.uint8)
    state = reference.step(state, sensor, mask, slots)

    messages = torch.zeros(1, 1, 6, reference.message_dim)
    metadata = torch.zeros(1, 1, 6, reference.meta_dim)
    for slot_index, slot in enumerate(slots):
        messages[0, 0, slot_index] = torch.tensor(slot.payload.astype(np.float32) / 128.0)
        metadata[0, 0, slot_index, 0] = 127.0 / 128.0 if slot.valid else 0.0
        metadata[0, 0, slot_index, 1] = np.clip(slot.age * 8, -128, 127) / 128.0
        metadata[0, 0, slot_index, 2] = 127.0 / 128.0
        metadata[0, 0, slot_index, 3] = ((slot_index + 1) * 127 // 6) / 128.0

    with torch.no_grad():
        hidden, role, message, task = model.forward_step(
            torch.tensor(sensor.astype(np.float32) / 128.0).reshape(1, 1, -1),
            torch.tensor(mask.astype(np.float32)).reshape(1, 1, -1),
            torch.zeros(1, 1, reference.hidden_dim),
            messages,
            metadata,
        )

    np.testing.assert_array_equal(_to_int8(hidden).reshape(-1), state.hidden)
    np.testing.assert_array_equal(_to_int8(role).reshape(-1), state.role_latent)
    np.testing.assert_array_equal(_to_int8(message).reshape(-1), state.outgoing)
    np.testing.assert_array_equal(
        _to_int8(task / reference.task_output_scale).reshape(-1), state.task_logits
    )


def test_trained_qat_checkpoint_export_runs_parity_gate(tmp_path):
    cfg = deepcopy(load_config("configs/qat_q7_smoke.yaml"))
    torch.manual_seed(int(cfg["seed"]))
    model = AutoRoleCell(cfg)
    checkpoint = tmp_path / "qat.pt"
    torch.save({"model": model.state_dict(), "cfg": cfg}, checkpoint)
    header = tmp_path / "weights_autorole.h"
    export_model_header(cfg, checkpoint, header)
    text = header.read_text(encoding="utf-8")
    assert "AUTOROLE_EXPORT_QAT_Q7 1" in text
    assert "AUTOROLE_QUANT_CONTRACT_CONTINUOUS_Q7_V2 1" in text


def test_trained_qat_export_supports_twelve_dimensional_messages(tmp_path):
    cfg = deepcopy(load_config("configs/qat_q7_smoke.yaml"))
    cfg["model"].update(
        {
            "hidden_dim": 8,
            "sensor_embed_dim": 8,
            "msg_embed_dim": 8,
            "message_dim": 12,
            "state_depth": 3,
        }
    )
    torch.manual_seed(int(cfg["seed"]))
    checkpoint = tmp_path / "message_12_qat.pt"
    torch.save({"model": AutoRoleCell(cfg).state_dict(), "cfg": cfg}, checkpoint)

    header = tmp_path / "message_12_weights.h"
    export_model_header(cfg, checkpoint, header)

    assert "#define AUTOROLE_MESSAGE_DIM 12" in header.read_text(encoding="utf-8")


def test_legacy_qat_checkpoint_export_verifies_discrete_action_contract(tmp_path):
    cfg = deepcopy(load_config("configs/qat_q7_smoke.yaml"))
    cfg["roles"]["mode"] = "legacy_discrete"
    torch.manual_seed(int(cfg["seed"]))
    model = AutoRoleCell(cfg)
    checkpoint = tmp_path / "legacy_qat.pt"
    torch.save({"model": model.state_dict(), "cfg": cfg}, checkpoint)

    header = tmp_path / "legacy_weights.h"
    export_model_header(cfg, checkpoint, header)

    text = header.read_text(encoding="utf-8")
    assert "AUTOROLE_QUANT_CONTRACT_Q7_V1 1" in text
    assert "autorole_legacy_action_table_q8[25]" in text
