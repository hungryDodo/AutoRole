#!/usr/bin/env python3
"""Export Keras model to TFLite flatbuffer for ESP32-S3 profiling.

Usage:
    python export_tflite.py --config configs/dscnn_random.yaml --out artifacts/

Exit Codes:
    0 - success
    1 - missing TF or other error
"""

import argparse
import json
import os
import sys

# Check TensorFlow availability BEFORE any TF imports
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("ERROR: TensorFlow not available.", file=sys.stderr)
    print("Please activate the .venv-tflite virtual environment:", file=sys.stderr)
    print("  source .venv-tflite/bin/activate", file=sys.stderr)
    sys.exit(1)

# Verify version
TF_VERSION = tf.__version__
print(f"TensorFlow version: {TF_VERSION}")

from model_defs import build_from_config, count_params


def export_tflite(config_path: str, out_dir: str) -> dict:
    """Export a model defined in a YAML config to TFLite flatbuffer.

    Args:
        config_path: Path to YAML config file.
        out_dir: Directory to write .tflite and metadata JSON.

    Returns:
        Metadata dict with conversion results.
    """
    # Load config and build model
    print(f"Loading config: {config_path}")
    model, config = build_from_config(config_path)

    model_name = config.get('model_name', 'unknown')
    input_shape = tuple(config.get('input_shape', [128, 9]))
    num_classes = config.get('num_classes', 8)
    quantization = config.get('quantization', 'float32')

    param_count = count_params(model)
    print(f"Model: {model_name}")
    print(f"Architecture: {config.get('architecture')}")
    print(f"Input shape: {input_shape}")
    print(f"Output classes: {num_classes}")
    print(f"Parameters: {param_count}")

    if param_count > 150_000:
        print(f"WARNING: Model has {param_count} params, exceeds 150K ESP32-S3 limit!", file=sys.stderr)

    # Convert to TFLite
    print("Converting to TFLite flatbuffer...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    # No quantization for first-pass profiling
    converter.optimizations = []
    converter.target_spec.supported_types = [tf.float32]

    tflite_model = converter.convert()
    tflite_size = len(tflite_model)

    print(f"TFLite model size: {tflite_size:,} bytes")

    # Write output
    model_dir = os.path.join(out_dir, 'phase4_0', 'models')
    os.makedirs(model_dir, exist_ok=True)

    tflite_path = os.path.join(model_dir, f"{model_name}.tflite")
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)

    print(f"Wrote: {tflite_path}")

    # Generate metadata
    metadata = {
        "model_name": model_name,
        "input_shape": list(input_shape),
        "num_classes": num_classes,
        "architecture": config.get('architecture'),
        "param_count": int(param_count),
        "tflite_size_bytes": tflite_size,
        "quantization": quantization,
        "tf_version": TF_VERSION,
        "output_path": tflite_path,
        "conversion_status": "success"
    }

    meta_path = os.path.join(model_dir, f"{model_name}_meta.json")
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"Wrote metadata: {meta_path}")

    return metadata


def main():
    parser = argparse.ArgumentParser(description='Export random-weight model to TFLite flatbuffer')
    parser.add_argument(
        '--config', required=True,
        help='Path to model YAML config file'
    )
    parser.add_argument(
        '--out', default='artifacts',
        help='Output directory (default: artifacts/)'
    )

    args = parser.parse_args()

    if not os.path.exists(args.config):
        print(f"ERROR: Config file not found: {args.config}", file=sys.stderr)
        sys.exit(1)

    try:
        metadata = export_tflite(args.config, args.out)
        print(f"\nExport complete: {metadata['output_path']}")
        print(f"Model size: {metadata['tflite_size_bytes']:,} bytes")
        print(f"Parameters: {metadata['param_count']:,}")
        sys.exit(0)
    except Exception as e:
        print(f"ERROR: Export failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()