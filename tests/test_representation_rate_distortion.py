"""Smoke tests for representation rate-distortion framework."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SWARM_ROOT = ROOT / "swarm_sense"
if str(SWARM_ROOT) not in sys.path:
    sys.path.insert(0, str(SWARM_ROOT))

from swarm_sense.experiments.representation_rate_distortion.extractor import (
    LabelOnly, FullLogits, TopKLogits, get_extractor, list_representations,
)


def test_label_only_extractor():
    import torch
    logits = torch.randn(8, 6)  # 8 samples, 6 classes
    ext = LabelOnly()
    labels = ext.extract(logits)
    assert labels.shape == (8,)
    assert labels.dtype in (np.int64, np.int32)


def test_full_logits_extractor():
    import torch
    logits = torch.randn(8, 6)
    ext = FullLogits()
    out = ext.extract(logits)
    assert out.shape == (8, 6)


def test_topk_logits_extractor():
    import torch
    logits = torch.randn(8, 6)
    ext = TopKLogits(k=2)
    out = ext.extract(logits)
    # For k=2, output is (N, k, 2) = (8, 2, 2): [class_idx, logit_value] per entry
    assert out.shape == (8, 2, 2)


def test_list_representations():
    reps = list_representations()
    assert "label_only" in reps
    assert "full_logits" in reps
    assert "topk_logits" in reps


def test_rd_cli_smoke(tmp_path: Path):
    # Generate synthetic data
    syn_out = tmp_path / "syn"
    syn_out.mkdir()
    subprocess.run(
        [sys.executable, "-m", "swarm_sense.datasets.preprocess",
         "--dataset", "synthetic", "--out", str(syn_out)],
        check=True, capture_output=True,
    )
    npz = syn_out / "synthetic_windowed.npz"

    out_dir = tmp_path / "rd_out"
    cmd = [
        sys.executable, "-m",
        "swarm_sense.experiments.representation_rate_distortion.run",
        "--data", str(npz),
        "--model", "mlp",
        "--epochs", "1",
        "--representations", "label_only,full_logits,topk_logits",
        "--bits", "2,4,8",
        "--top-k", "2",
        "--out", str(out_dir),
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert "results" in result.stdout or "csv" in result.stdout

    # Check CSV was written
    csv_path = out_dir / "results.csv"
    assert csv_path.exists(), f"CSV not found at {csv_path}"


import numpy as np
