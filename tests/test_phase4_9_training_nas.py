"""Smoke tests for Phase 4.9 NAS training pipeline."""
from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

import torch

from swarm_sense.training.train_candidate import (
    CandidateConfig,
    build_nas_model,
    load_candidates,
    f1_score_macro_np,
    accuracy_score_np,
)


def test_build_cnn1d():
    cfg = CandidateConfig(
        rank=1, score=0.999, architecture_family="CNN1D",
        num_blocks=3, channels_block0=4, channels_block1=16,
        kernel_size=11, stride_block0=4, pool_after_block0=False,
        depthwise_separable=False, tcn_dilation_pattern=[1, 2, 4, 8],
        dropout_rate=0.0, normalization="batchnorm",
        peak_kb=8.0, expressiveness=1.0, latency_surrogate=843673.6,
        risk_level="low", memory_blocked=False,
    )
    model = build_nas_model(cfg, in_channels=27, window_size=512, num_classes=12)
    x = torch.randn(2, 512, 27)
    out = model(x)
    assert out.shape == (2, 12)


def test_build_dscnn():
    cfg = CandidateConfig(
        rank=2, score=0.999, architecture_family="DSCNN",
        num_blocks=3, channels_block0=16, channels_block1=16,
        kernel_size=11, stride_block0=4, pool_after_block0=False,
        depthwise_separable=True, tcn_dilation_pattern=[1, 2],
        dropout_rate=0.0, normalization="layernorm",
        peak_kb=8.0, expressiveness=1.0, latency_surrogate=1302569.0,
        risk_level="low", memory_blocked=False,
    )
    model = build_nas_model(cfg, in_channels=27, window_size=512, num_classes=12)
    x = torch.randn(2, 512, 27)
    out = model(x)
    assert out.shape == (2, 12)


def test_build_mlp():
    cfg = CandidateConfig(
        rank=11, score=0.993, architecture_family="MLP",
        num_blocks=3, channels_block0=32, channels_block1=32,
        kernel_size=11, stride_block0=1, pool_after_block0=False,
        depthwise_separable=False, tcn_dilation_pattern=[1, 2, 4, 8],
        dropout_rate=0.0, normalization="batchnorm",
        peak_kb=32.0, expressiveness=1.0, latency_surrogate=11480268.8,
        risk_level="low", memory_blocked=False,
    )
    model = build_nas_model(cfg, in_channels=27, window_size=512, num_classes=12)
    x = torch.randn(2, 512, 27)
    out = model(x)
    assert out.shape == (2, 12)


def test_load_candidates():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        writer = csv.DictWriter(f, fieldnames=[
            "rank", "score", "architecture_family", "num_blocks",
            "channels_block0", "channels_block1", "kernel_size",
            "stride_block0", "pool_after_block0", "depthwise_separable",
            "tcn_dilation_pattern", "dropout_rate", "normalization",
            "peak_kb", "expressiveness", "latency_surrogate",
            "risk_level", "memory_blocked",
        ])
        writer.writeheader()
        writer.writerow({
            "rank": "1", "score": "0.999", "architecture_family": "CNN1D",
            "num_blocks": "3", "channels_block0": "4", "channels_block1": "16",
            "kernel_size": "11", "stride_block0": "4",
            "pool_after_block0": "False", "depthwise_separable": "False",
            "tcn_dilation_pattern": "[1, 2, 4, 8]", "dropout_rate": "0.0",
            "normalization": "batchnorm", "peak_kb": "8.0",
            "expressiveness": "1.0", "latency_surrogate": "843673.6",
            "risk_level": "low", "memory_blocked": "False",
        })
        writer.writerow({
            "rank": "2", "score": "0.998", "architecture_family": "DSCNN",
            "num_blocks": "3", "channels_block0": "16", "channels_block1": "16",
            "kernel_size": "11", "stride_block0": "4",
            "pool_after_block0": "False", "depthwise_separable": "True",
            "tcn_dilation_pattern": "[1, 2]", "dropout_rate": "0.0",
            "normalization": "layernorm", "peak_kb": "8.0",
            "expressiveness": "1.0", "latency_surrogate": "1302569.0",
            "risk_level": "low", "memory_blocked": "False",
        })
        csv_path = Path(f.name)

    try:
        candidates = load_candidates(csv_path, top_k=5)
        assert len(candidates) == 2
        assert candidates[0].rank == 1
        assert candidates[0].architecture_family == "CNN1D"
        assert candidates[1].rank == 2
        assert candidates[1].architecture_family == "DSCNN"
        assert candidates[1].pool_after_block0 is False
        assert candidates[1].depthwise_separable is True
    finally:
        csv_path.unlink()


def test_metrics():
    y_true = torch.tensor([0, 1, 2, 0, 1, 2])
    y_pred = torch.tensor([0, 1, 0, 0, 2, 2])
    acc = accuracy_score_np(y_true.numpy(), y_pred.numpy())
    assert 0.0 < acc <= 1.0
    f1 = f1_score_macro_np(y_true.numpy(), y_pred.numpy())
    assert 0.0 <= f1 <= 1.0


if __name__ == "__main__":
    test_build_cnn1d()
    test_build_dscnn()
    test_build_mlp()
    test_load_candidates()
    test_metrics()
    print("All smoke tests passed.")