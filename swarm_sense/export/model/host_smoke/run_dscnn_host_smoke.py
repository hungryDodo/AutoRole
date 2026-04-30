"""Host inference smoke for DSCNN → router integration.

Tests the full pipeline:
  synthetic_window → DSCNN_inference → [label, confidence, margin] → protocol_encode
"""

from __future__ import annotations

import sys
from pathlib import Path
import json

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swarm_sense.models.dscnn import DSCNNBaseline


def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max())
    return e / e.sum()


def inference_with_router_output(model, window: np.ndarray):
    """Run inference and produce router-ready output."""
    # window: (window_size, in_channels)
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(window).float().unsqueeze(0)  # (1, W, C)
        logits = model(x).numpy()[0]  # (num_classes,)

    probs = softmax(logits)
    label = int(probs.argmax())
    confidence = float(probs.max())
    sorted_probs = np.sort(probs)[::-1]
    margin = float(sorted_probs[0] - sorted_probs[1])

    return {
        "logits": logits,
        "probabilities": probs,
        "predicted_label": label,
        "confidence": confidence,
        "margin": margin,
        "num_classes": len(logits)
    }


def simulate_router_message(node_id: int, result: dict, seq_id: int = 1) -> dict:
    """Simulate creating a router message from inference result."""
    ROUTER_SCALE = 1024
    return {
        "node_id": node_id,
        "predicted_label": result["predicted_label"],
        "confidence_q": int(result["confidence"] * ROUTER_SCALE),
        "margin_q": int(result["margin"] * ROUTER_SCALE),
        "seq_id": seq_id,
        "timestamp_ms": 1000
    }


def check_message_valid(msg: dict) -> bool:
    """Verify message fields are within valid ranges."""
    if not (0 <= msg["node_id"] <= 2):
        return False
    if not (0 <= msg["predicted_label"] <= 12):
        return False
    if not (0 <= msg["confidence_q"] <= 1024):
        return False
    if not (0 <= msg["margin_q"] <= 1024):
        return False
    if msg["seq_id"] < 0:
        return False
    if msg["timestamp_ms"] < 0:
        return False
    return True


def main():
    print("=== DSCNN Host Inference Smoke ===\n")

    # Config
    window_size = 512
    in_channels = 9
    num_classes = 13
    hidden_channels = 32

    # Build model
    print(f"Building DSCNN (hidden={hidden_channels}, classes={num_classes}, in_ch={in_channels})...")
    model = DSCNNBaseline(in_channels=in_channels, num_classes=num_classes, hidden_channels=hidden_channels)
    model.eval()

    # Count params
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_params}")
    print(f"  Estimated flash: {total_params * 4 / 1024:.1f} KB")

    # Create synthetic window
    print(f"\nCreating synthetic window ({window_size}, {in_channels})...")
    np.random.seed(42)
    window = np.random.randn(window_size, in_channels).astype(np.float32)

    # Run inference
    print("Running inference...")
    result = inference_with_router_output(model, window)

    print(f"  num_classes: {result['num_classes']}")
    print(f"  predicted_label: {result['predicted_label']}")
    print(f"  confidence: {result['confidence']:.4f} (in [0,1]: {0 <= result['confidence'] <= 1})")
    print(f"  margin: {result['margin']:.4f} (>= 0: {result['margin'] >= 0})")

    # Create router message
    print("\nSimulating router message...")
    msg = simulate_router_message(node_id=1, result=result)
    print(f"  node_id: {msg['node_id']}")
    print(f"  predicted_label: {msg['predicted_label']}")
    print(f"  confidence_q: {msg['confidence_q']} (scale=1024)")
    print(f"  margin_q: {msg['margin_q']} (scale=1024)")

    # Validate
    checks = [
        ("label in [0, num_classes-1]", 0 <= result["predicted_label"] < num_classes),
        ("confidence in [0, 1]", 0 <= result["confidence"] <= 1),
        ("margin >= 0", result["margin"] >= 0),
        ("margin <= 1", result["margin"] <= 1),
        ("confidence_q in [0, 1024]", 0 <= msg["confidence_q"] <= 1024),
        ("margin_q in [0, 1024]", 0 <= msg["margin_q"] <= 1024),
        ("message valid", check_message_valid(msg)),
    ]

    print("\n=== Validation Checks ===")
    all_pass = True
    for name, passed in checks:
        status = "PASS" if passed else "FAIL"
        print(f"  {name}: {status}")
        if not passed:
            all_pass = False

    if all_pass:
        print("\n=== ALL TESTS PASSED ===")
        return 0
    else:
        print("\n=== TESTS FAILED ===")
        return 1


if __name__ == "__main__":
    sys.exit(main())