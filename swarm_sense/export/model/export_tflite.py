#!/usr/bin/env python3
"""Export Keras model to TFLite flatbuffer for ESP32-S3 profiling.

Supports FP32 (default) and INT8 quantization via --quantization flag.

INT8 export uses a synthetic representative dataset (random floats [0,1])
for calibration, which is sufficient for structural validation. For production
accuracy, replace the representative dataset with real sample data.

Usage:
    # FP32 export (default):
    python export_tflite.py --config configs/cnn1d_small.yaml --out artifacts/

    # INT8 export:
    python export_tflite.py --config configs/cnn1d_small.yaml --out artifacts/ \
        --quantization int8

Exit Codes:
    0 - success
    1 - missing TF or other error
    2 - invalid quantization mode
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


def make_representative_dataset(input_shape, num_samples=100, seed=42):
    """Generate synthetic representative dataset for INT8 calibration.

    Uses random floats in [0, 1] which approximates normalized sensor data.
    For production accuracy, replace with real sample data from target domain.

    The dataset yields batches of shape (1, *input_shape) with float32 values.

    Args:
        input_shape: Tuple of input dimensions e.g. (128, 9)
        num_samples: Number of calibration samples (default 100)
        seed: Random seed for reproducibility

    Yields:
        Numpy arrays of shape (1, *input_shape) with float32 values in [0, 1]
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    for _ in range(num_samples):
        # Uniform distribution [0, 1] — approximates normalized accelerometer data
        # Include batch dimension (1, ...) as required by TFLite converter
        sample = rng.uniform(0.0, 1.0, size=input_shape).astype(np.float32)
        yield [sample]


def export_tflite(config_path: str, out_dir: str, quantization: str = 'float32') -> dict:
    """Export a model defined in a YAML config to TFLite flatbuffer.

    Args:
        config_path: Path to YAML config file.
        out_dir: Directory to write .tflite and metadata JSON.
        quantization: 'float32' or 'int8'

    Returns:
        Metadata dict with conversion results.

    Raises:
        ValueError: If quantization mode is invalid
    """
    if quantization not in ('float32', 'int8'):
        raise ValueError(f"Invalid quantization: {quantization}. Must be 'float32' or 'int8'")

    # Load config and build model
    print(f"Loading config: {config_path}")
    model, config = build_from_config(config_path)

    model_name = config.get('model_name', 'unknown')
    input_shape = tuple(config.get('input_shape', [128, 9]))
    num_classes = config.get('num_classes', 8)

    param_count = count_params(model)
    print(f"Model: {model_name}")
    print(f"Architecture: {config.get('architecture')}")
    print(f"Input shape: {input_shape}")
    print(f"Output classes: {num_classes}")
    print(f"Parameters: {param_count}")
    print(f"Quantization: {quantization}")

    if param_count > 150_000:
        print(f"WARNING: Model has {param_count} params, exceeds 150K ESP32-S3 limit!", file=sys.stderr)

    # Convert to TFLite
    print(f"Converting to TFLite flatbuffer ({quantization})...")

    if quantization == 'float32':
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = []
        converter.target_spec.supported_types = [tf.float32]
        tflite_model = converter.convert()
        tflite_size = len(tflite_model)
        quant_info = None

    else:  # int8
        # INT8 requires concrete function path to avoid SavedModel reshape/conv1d
        # issues seen with from_keras_model(). Using get_concrete_function
        # ensures correct tensor shapes are preserved through conversion.
        @tf.function
        def inference_fn(x):
            return model(x)

        # Concrete function with explicit batch=1 input shape
        # Shape (1, 128, 9) for standard HAR window
        concrete_func = inference_fn.get_concrete_function(
            tf.TensorSpec(shape=(1, *input_shape), dtype=tf.float32, name='input')
        )

        converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = lambda: make_representative_dataset(input_shape)
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8

        tflite_model = converter.convert()
        tflite_size = len(tflite_model)

        # Extract quantization details from the converted model
        quant_info = _extract_int8_quantization_info(tflite_model)

    print(f"TFLite model size: {tflite_size:,} bytes")

    # Write output
    model_dir = os.path.join(out_dir, 'phase4_3', 'models')
    os.makedirs(model_dir, exist_ok=True)

    # Filename includes quantization suffix
    suffix = f"_{quantization}" if quantization != 'float32' else ''
    tflite_path = os.path.join(model_dir, f"{model_name}{suffix}.tflite")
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

    if quant_info:
        metadata["int8_quantization"] = quant_info

    meta_path = os.path.join(model_dir, f"{model_name}{suffix}_meta.json")
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"Wrote metadata: {meta_path}")

    return metadata


def _extract_int8_quantization_info(tflite_model: bytes) -> dict:
    """Extract INT8 quantization parameters from a TFLite flatbuffer.

    Returns scales and zero points for input/output tensors to allow
    firmware to correctly convert between float and int8.

    Uses tf.lite.Interpreter to read quantization parameters.

    Args:
        tflite_model: Raw bytes of TFLite flatbuffer

    Returns:
        Dict with input/output dtype, scales, zero_points, or None on failure
    """
    try:
        import tempfile
        # Write to temp file for interpreter to read
        with tempfile.NamedTemporaryFile(suffix='.tflite', delete=False) as f:
            f.write(tflite_model)
            temp_path = f.name

        try:
            interpreter = tf.lite.Interpreter(model_path=temp_path)
            interpreter.allocate_tensors()
            input_details = interpreter.get_input_details()[0]
            output_details = interpreter.get_output_details()[0]

            input_qp = input_details.get('quantization_parameters', {})
            output_qp = output_details.get('quantization_parameters', {})

            return {
                "input_dtype": "int8",
                "output_dtype": "int8",
                "input_scale": float(input_qp.get('scales', [None])[0]) if input_qp.get('scales') else None,
                "input_zero_point": int(input_qp.get('zero_points', [None])[0]) if input_qp.get('zero_points') else None,
                "output_scale": float(output_qp.get('scales', [None])[0]) if output_qp.get('scales') else None,
                "output_zero_point": int(output_qp.get('zero_points', [None])[0]) if output_qp.get('zero_points') else None,
                "note": "Per-tensor quantization; firmware must dequantize output to float for softmax"
            }
        finally:
            os.unlink(temp_path)
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(
        description='Export Keras model to TFLite flatbuffer (FP32 or INT8)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # FP32 export (default):
  python export_tflite.py --config configs/cnn1d_small.yaml --out artifacts/

  # INT8 export with synthetic calibration:
  python export_tflite.py --config configs/dscnn_v2_small.yaml --out artifacts/ \\
      --quantization int8
        """
    )
    parser.add_argument(
        '--config', required=True,
        help='Path to model YAML config file'
    )
    parser.add_argument(
        '--out', default='artifacts',
        help='Output directory (default: artifacts/)'
    )
    parser.add_argument(
        '--quantization', default='float32', choices=['float32', 'int8'],
        help='Quantization mode: float32 (default) or int8'
    )

    args = parser.parse_args()

    if not os.path.exists(args.config):
        print(f"ERROR: Config file not found: {args.config}", file=sys.stderr)
        sys.exit(1)

    try:
        metadata = export_tflite(args.config, args.out, quantization=args.quantization)
        print(f"\nExport complete: {metadata['output_path']}")
        print(f"Model size: {metadata['tflite_size_bytes']:,} bytes")
        print(f"Parameters: {metadata['param_count']:,}")
        print(f"Quantization: {metadata['quantization']}")
        if 'int8_quantization' in metadata:
            qi = metadata['int8_quantization']
            print(f"Input scale: {qi.get('input_scale')}, zero_point: {qi.get('input_zero_point')}")
            print(f"Output scale: {qi.get('output_scale')}, zero_point: {qi.get('output_zero_point')}")
        sys.exit(0)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)
    except Exception as e:
        print(f"ERROR: Export failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()