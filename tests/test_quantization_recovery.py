from copy import deepcopy

import pytest

from autorole.train.quantization_recovery import run_quantization_recovery
from autorole.utils.config import load_config


def test_quantization_recovery_closes_exported_integer_loop():
    cfg = deepcopy(load_config("configs/default.yaml"))
    cfg["data"]["num_nodes"] = 3
    cfg["data"]["num_steps"] = 10
    cfg["training"]["sequence_chunk"] = 4
    report = run_quantization_recovery(
        cfg, float_epochs=1, qat_epochs=1, device="cpu"
    )
    assert report["train_steps"] == 7
    assert report["validation_steps"] == 3
    assert report["exported_integer"]["max_qat_integer_lsb"] == 0
    assert report["exported_integer"]["accuracy"] == report["qat_q7"]["accuracy"]
    assert "loss_recovery_fraction" in report


def test_quantization_recovery_rejects_task_scaled_contract() -> None:
    cfg = deepcopy(load_config("configs/qat_q7_smoke.yaml"))
    cfg["model"]["quantization"]["task_output_scale_log2"] = 1

    with pytest.raises(ValueError, match="only fixed-Q7"):
        run_quantization_recovery(cfg, float_epochs=1, qat_epochs=1)
