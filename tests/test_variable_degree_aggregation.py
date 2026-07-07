import torch

from autorole.models.cell import AutoRoleCell
from autorole.utils.config import load_config


def test_variable_degree_aggregation_returns_fixed_size():
    cfg = load_config("configs/default.yaml")
    model = AutoRoleCell(cfg)
    b, n, m = 1, 3, cfg["graph"]["max_neighbors"]
    msg = torch.zeros(b, n, m, cfg["model"]["message_dim"])
    meta = torch.zeros(b, n, m, cfg["model"].get("meta_dim", 4))
    meta[:, 0, :1, 0] = 1
    meta[:, 1, :3, 0] = 1
    out = model.aggregate(msg, meta)
    assert out.shape == (b, n, cfg["model"]["msg_embed_dim"] * 2 + 2)
