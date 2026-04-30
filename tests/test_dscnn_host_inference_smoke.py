"""pytest wrapper for DSCNN host inference smoke."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_dscnn_host_inference_smoke_runs():
    """Host inference smoke runs and passes."""
    result = subprocess.run(
        [sys.executable, "swarm_sense/export/model/host_smoke/run_dscnn_host_smoke.py"],
        cwd=ROOT,
        capture_output=True,
        text=True
    )
    assert result.returncode == 0, f"smoke failed: {result.stderr}"
    assert "ALL TESTS PASSED" in result.stdout, f"No pass in output: {result.stdout}"


def test_dscnn_inference_produces_valid_label():
    """Inference produces a valid label in [0, num_classes)."""
    import numpy as np
    import torch
    import sys
    from pathlib import Path
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT))
    from swarm_sense.models.dscnn import DSCNNBaseline

    model = DSCNNBaseline(in_channels=9, num_classes=13, hidden_channels=32)
    model.eval()

    window = np.random.randn(512, 9).astype(np.float32)
    with torch.no_grad():
        logits = model(torch.from_numpy(window).unsqueeze(0)).numpy()[0]

    probs = np.exp(logits - logits.max())
    probs = probs / probs.sum()
    label = int(probs.argmax())

    assert 0 <= label < 13, f"label {label} out of range [0, 13)"


def test_dscnn_confidence_in_valid_range():
    """Confidence is always in [0, 1]."""
    import numpy as np
    import torch
    import sys
    from pathlib import Path
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT))
    from swarm_sense.models.dscnn import DSCNNBaseline

    model = DSCNNBaseline(in_channels=9, num_classes=13, hidden_channels=32)
    model.eval()

    # Run multiple inferences
    for seed in range(5):
        np.random.seed(seed)
        window = np.random.randn(512, 9).astype(np.float32)
        with torch.no_grad():
            logits = model(torch.from_numpy(window).unsqueeze(0)).numpy()[0]

        probs = np.exp(logits - logits.max())
        probs = probs / probs.sum()
        confidence = float(probs.max())

        assert 0 <= confidence <= 1, f"confidence {confidence} out of [0,1]"


def test_dscnn_margin_non_negative():
    """Margin (top1 - top2 probability) is always non-negative."""
    import numpy as np
    import torch
    import sys
    from pathlib import Path
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT))
    from swarm_sense.models.dscnn import DSCNNBaseline

    model = DSCNNBaseline(in_channels=9, num_classes=13, hidden_channels=32)
    model.eval()

    for seed in range(5):
        np.random.seed(seed)
        window = np.random.randn(512, 9).astype(np.float32)
        with torch.no_grad():
            logits = model(torch.from_numpy(window).unsqueeze(0)).numpy()[0]

        probs = np.exp(logits - logits.max())
        probs = probs / probs.sum()
        sorted_probs = np.sort(probs)[::-1]
        margin = float(sorted_probs[0] - sorted_probs[1])

        assert margin >= 0, f"margin {margin} is negative"


def test_model_export_contract_smoke():
    """Export config can be parsed."""
    import yaml
    from pathlib import Path
    ROOT = Path(__file__).resolve().parents[1]
    config_path = ROOT / "swarm_sense" / "export" / "model" / "configs" / "dscnn_tiny.yaml"

    if not config_path.exists():
        pytest.skip(f"Config not found: {config_path}")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    assert config["model_name"] == "dscnn"
    assert config["num_classes"] == 13
    assert config["in_channels"] == 9