import torch
from autorole.models.cell import AutoRoleCell
from autorole.utils.config import load_config


def test_cell_forward_shapes():
    cfg = load_config('configs/default.yaml')
    model = AutoRoleCell(cfg)
    b, n, m = 2, 5, cfg['graph']['max_neighbors']
    x = torch.zeros(b, n, cfg['model']['sensor_dim'])
    mask = torch.ones_like(x)
    h = torch.zeros(b, n, cfg['model']['hidden_dim'])
    msg = torch.zeros(b, n, m, cfg['model']['message_dim'])
    meta = torch.zeros(b, n, m, cfg['model']['meta_dim']); meta[...,0] = 1
    h2, role, out_msg, task = model.forward_step(x, mask, h, msg, meta)
    assert h2.shape == h.shape
    assert role.shape[-1] == cfg['model']['role_count']
    assert out_msg.shape[-1] == cfg['model']['message_dim']
    assert task.shape[-1] == cfg['model']['task_dim']
