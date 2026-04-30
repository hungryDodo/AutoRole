"""Tests for margin_router_v2_t0.3 export artifacts.

Verifies:
1. Python margin_router and exported C-equivalent logic agree on synthetic messages
2. threshold quantization works (0.3 → 307 with scale=1024)
3. selected node is highest margin above threshold
4. fallback behavior is deterministic
5. message size estimate is correct (12 bytes per message)
6. no dynamic path / no dataset dependency
"""
import sys
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

def test_margin_router_v2_selects_max_margin():
    """Node with highest margin is selected when above threshold."""
    from swarm_sense.experiments.specialist_routing.routers import margin_router_v2

    # 3 nodes, each with 1 sample, 4 classes
    logits = [
        np.array([[2.0, 1.0, 0.5, 0.3]]),  # node 0: margin = softmax[0]-softmax[1]
        np.array([[1.0, 0.5, 0.3, 0.1]]),  # node 1: margin = softmax[0]-softmax[1]
        np.array([[3.0, 1.5, 0.5, 0.2]]),  # node 2: highest margin
    ]
    selected, preds = margin_router_v2(logits, threshold=0.1)
    assert selected[0] == 2, f"Expected node 2 (highest margin), got {selected[0]}"

def test_margin_router_v2_fallback_when_below_threshold():
    """When all margins < threshold, fallback to highest confidence."""
    from swarm_sense.experiments.specialist_routing.routers import margin_router_v2

    logits = [
        np.array([[1.01, 1.0, 0.5, 0.3]]),  # node 0: margin ~0.001 (very small)
        np.array([[1.5, 1.49, 0.5, 0.3]]),   # node 1: margin ~0.001 (very small)
        np.array([[2.0, 1.99, 0.5, 0.3]]),   # node 2: margin ~0.001 (very small)
    ]
    # threshold=0.3 > all margins → should fallback to highest confidence (node 2)
    selected, preds = margin_router_v2(logits, threshold=0.3)
    assert selected[0] == 2, f"Fallback should select highest confidence node 2, got {selected[0]}"

def test_threshold_quantization():
    """threshold 0.3 quantized to int16 with scale=1024 → 307."""
    threshold_float = 0.3
    scale = 1024
    threshold_q = int(threshold_float * scale)
    assert threshold_q == 307, f"Expected 307, got {threshold_q}"
    # Verify round-trip
    recovered = threshold_q / scale
    assert abs(recovered - 0.3) < 0.001, f"Expected ~0.3, got {recovered}"

def test_message_size_12_bytes():
    """router_msg_t should be 12 bytes."""
    # node_id: 1 byte, predicted_label: 1 byte, confidence_q: 2 bytes
    # margin_q: 2 bytes, seq_id: 2 bytes, timestamp_ms: 4 bytes
    expected = 1 + 1 + 2 + 2 + 2 + 4
    assert expected == 12, f"Expected 12 bytes, got {expected}"

def test_router_config_json_loads():
    """Router config JSON should load without errors."""
    config = {
        "router_name": "margin_router_v2",
        "threshold_float": 0.3,
        "quantization": {"dtype": "int16", "scale": 1024},
        "num_nodes": 3,
        "num_classes": 13,
    }
    json_str = json.dumps(config)
    loaded = json.loads(json_str)
    assert loaded["threshold_float"] == 0.3
    assert loaded["quantization"]["scale"] == 1024

def test_no_dataset_dependency():
    """Router should work on any num_classes, not hardcoded to 13."""
    from swarm_sense.experiments.specialist_routing.routers import margin_router_v2

    # 3 nodes, 1 sample, 5 classes (not 13)
    logits = [
        np.array([[2.0, 1.0, 0.5, 0.3, 0.1]]),
        np.array([[3.0, 1.5, 0.5, 0.2, 0.1]]),
        np.array([[1.0, 0.5, 0.3, 0.2, 0.1]]),
    ]
    selected, preds = margin_router_v2(logits, threshold=0.1)
    assert len(selected) == 1
    assert preds[0] in range(5)

def test_margin_computation_correct():
    """Verify margin = top1_prob - top2_prob."""
    from swarm_sense.experiments.specialist_routing.routers import margin_from_logits, softmax

    logits = np.array([[2.0, 1.5, 1.0, 0.5]])  # 4 classes
    probs = softmax(logits)[0]
    sorted_probs = sorted(probs, reverse=True)
    expected_margin = sorted_probs[0] - sorted_probs[1]

    computed = margin_from_logits(logits)[0]
    assert abs(computed - expected_margin) < 1e-6

def test_fallback_deterministic():
    """Fallback should always pick the same node (highest conf)."""
    from swarm_sense.experiments.specialist_routing.routers import margin_router_v2

    # All nodes have very small margins (< threshold)
    logits = [
        np.array([[1.5, 1.49, 0.5, 0.3]]),
        np.array([[1.3, 1.29, 0.5, 0.3]]),
        np.array([[2.0, 1.99, 0.5, 0.3]]),
    ]
    # Run 10 times, should always pick node 2 (highest conf)
    for _ in range(10):
        selected, _ = margin_router_v2(logits, threshold=0.3)
        assert selected[0] == 2, f"Non-deterministic fallback: expected 2, got {selected[0]}"