import pytest
import torch

from autorole.models.cell import AutoRoleCell
from autorole.models.quant import firmware_mailbox_metadata
from autorole.train.precision import resolve_training_precision
from autorole.utils.config import load_config


def test_fp32_precision_is_explicit():
    policy = resolve_training_precision({"training": {"precision": "fp32"}}, "cpu")
    assert policy.requested == "fp32"
    assert policy.effective == "fp32"
    assert not policy.use_amp


def test_amp_request_falls_back_cleanly_on_cpu():
    policy = resolve_training_precision({"training": {"precision": "amp_fp16"}}, "cpu")
    assert policy.requested == "amp_fp16"
    assert policy.effective == "fp32"
    assert not policy.use_amp


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
def test_amp_qat_backward_smoke_on_cuda():
    cfg = load_config("configs/qat_q7_smoke.yaml")
    cfg["training"]["precision"] = "amp_fp16"
    policy = resolve_training_precision(cfg, "cuda")
    model = AutoRoleCell(cfg).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = policy.scaler()
    nodes, slots = 2, cfg["hardware"]["max_mailbox_neighbors"]
    sensor = torch.zeros(1, nodes, cfg["model"]["sensor_dim"], device="cuda")
    mask = torch.ones_like(sensor)
    hidden = torch.zeros(1, nodes, cfg["model"]["hidden_dim"], device="cuda")
    messages = torch.zeros(1, nodes, slots, cfg["model"]["message_dim"], device="cuda")
    metadata = firmware_mailbox_metadata(
        1, nodes, slots, cfg["model"]["meta_dim"], valid_slots=4, device="cuda"
    )
    with policy.autocast():
        _, _, _, task = model.forward_step(sensor, mask, hidden, messages, metadata)
        loss = task.square().mean()
    optimizer.zero_grad()
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    assert policy.effective == "amp_fp16"
