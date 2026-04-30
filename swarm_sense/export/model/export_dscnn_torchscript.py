"""Export DSCNN as torchscript for host inference smoke.

This script produces:
1. A torchscript traced model (.pt)
2. Model metadata JSON
3. [If TensorFlow available] TFLite flatbuffer (skipped if not)

TFLite conversion requires TensorFlow which may not be installed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swarm_sense.models.dscnn import DSCNNBaseline


def softmax_np(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max())
    return e / e.sum()


def inference_from_logtis(logits: np.ndarray):
    """Extract label/confidence/margin from logits."""
    probs = softmax_np(logits)
    label = int(probs.argmax())
    confidence = float(probs.max())
    sorted_probs = np.sort(probs)[::-1]
    margin = float(sorted_probs[0] - sorted_probs[1])
    return label, confidence, margin


def build_tiny_dscnn(num_classes=13, in_channels=9, hidden_channels=32):
    """Build a tiny DS-CNN for smoke testing."""
    model = DSCNNBaseline(in_channels=in_channels, num_classes=num_classes, hidden_channels=hidden_channels)
    return model


def export_torchscript(model, example_input, out_path: Path):
    """Trace and save as torchscript."""
    model.eval()
    traced = torch.jit.trace(model, example_input)
    traced.save(str(out_path))
    return out_path


def export_metadata(model, in_channels, num_classes, window_size, out_path: Path):
    """Write metadata JSON."""
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())

    metadata = {
        "model_name": "dscnn",
        "architecture": "DSCNNBaseline",
        "hidden_channels": model.pwconv1.out_channels,  # from first pwconv
        "in_channels": in_channels,
        "num_classes": num_classes,
        "window_size": window_size,
        "total_parameters": total_params,
        "estimated_flash_kb": total_params * 4 / 1024,
        "input_shape": [1, window_size, in_channels],
        "output_shape": [1, num_classes],
        "export_format": "torchscript",
        "quantization": "float32",
        "router_integration": {
            "label": "argmax(logits)",
            "confidence": "max(softmax(logits))",
            "margin": "softmax[top1] - softmax[top2]",
            "requires": ["numpy for softmax", "no external dependencies"]
        }
    }
    with open(out_path, "w") as f:
        json.dump(metadata, f, indent=2)
    return metadata


def check_tensorflow():
    """Check if TensorFlow is available for TFLite conversion."""
    try:
        import tensorflow as tf
        return True, tf.__version__
    except ImportError:
        return False, None


def main():
    parser = argparse.ArgumentParser(description="Export DSCNN as torchscript (host inference smoke)")
    parser.add_argument("--out-dir", type=Path, default=Path("swarm_sense/export/model/"))
    parser.add_argument("--num-classes", type=int, default=13)
    parser.add_argument("--in-channels", type=int, default=9)
    parser.add_argument("--window-size", type=int, default=512)
    parser.add_argument("--hidden-channels", type=int, default=32)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "weights").mkdir(exist_ok=True)

    print("=== DSCNN TorchScript Export ===")

    # Build model
    print("Building tiny DSCNN model...")
    model = build_tiny_dscnn(
        num_classes=args.num_classes,
        in_channels=args.in_channels,
        hidden_channels=args.hidden_channels
    )
    model.eval()

    # Example input for tracing
    example_input = torch.randn(1, args.window_size, args.in_channels)

    # Export torchscript
    pt_path = args.out_dir / "weights" / "dscnn_tiny.pt"
    print(f"Exporting torchscript to {pt_path}...")
    export_torchscript(model, example_input, pt_path)
    print(f"Torchscript saved: {pt_path}")

    # Export metadata
    meta_path = args.out_dir / "weights" / "dscnn_tiny_metadata.json"
    metadata = export_metadata(model, args.in_channels, args.num_classes, args.window_size, meta_path)
    print(f"Metadata saved: {meta_path}")
    print(f"  Total params: {metadata['total_parameters']}")
    print(f"  Estimated flash: {metadata['estimated_flash_kb']:.1f} KB")

    # Test inference
    print("\nTesting inference...")
    loaded = torch.jit.load(str(pt_path))
    test_input = torch.randn(1, args.window_size, args.in_channels)
    logits = loaded(test_input).detach().numpy()[0]
    label, confidence, margin = inference_from_logtis(logits)
    print(f"  Logit shape: {logits.shape}")
    print(f"  Label: {label}, Confidence: {confidence:.4f}, Margin: {margin:.4f}")
    print(f"  Confidence in [0,1]: {0 <= confidence <= 1}")
    print(f"  Margin >= 0: {margin >= 0}")

    # Check TensorFlow
    tf_available, tf_version = check_tensorflow()
    if tf_available:
        print(f"\nTensorFlow {tf_version} available — TFLite conversion would be possible")
        print("  [TFLite conversion not implemented in this script]")
    else:
        print("\nTensorFlow NOT available — TFLite conversion SKIPPED")
        print("  This is expected in minimal environments")

    print("\n=== Export Complete ===")
    print(f"Artifacts: {pt_path}, {meta_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())