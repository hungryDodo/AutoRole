#!/usr/bin/env python3
"""Host-side smoke test for TFLite flatbuffer models.

Loads a .tflite file via tf.lite.Interpreter, runs inference with
synthetic random input, and reports logits, predicted class, and confidence.

Usage:
    python run_tflite_smoke.py artifacts/phase4_0/models/dscnn_random.tflite

Exit Codes:
    0 - PASS (inference ran without error)
    1 - FAIL (error occurred)
"""

import argparse
import sys
import os

# Check TensorFlow availability
try:
    import tensorflow as tf
except ImportError:
    print("FAIL: TensorFlow not available.", file=sys.stderr)
    print("Please activate the .venv-tflite environment:", file=sys.stderr)
    print("  source .venv-tflite/bin/activate", file=sys.stderr)
    sys.exit(1)


def run_smoke_test(tflite_path: str) -> bool:
    """Load and run TFLite model with synthetic input.

    Args:
        tflite_path: Path to .tflite flatbuffer file.

    Returns:
        True if inference succeeded, False otherwise.
    """
    if not os.path.exists(tflite_path):
        print(f"FAIL: File not found: {tflite_path}", file=sys.stderr)
        return False

    print(f"Loading TFLite model: {tflite_path}")
    print(f"TensorFlow: {tf.__version__}")

    # Load model
    model = tf.lite.Interpreter(model_path=tflite_path)
    model.allocate_tensors()

    # Get input/output tensor info
    input_details = model.get_input_details()
    output_details = model.get_output_details()

    print(f"\nInput tensors: {len(input_details)}")
    for idx, inp in enumerate(input_details):
        print(f"  [{idx}] name={inp['name']} shape={inp['shape']} dtype={inp['dtype']}")

    print(f"\nOutput tensors: {len(output_details)}")
    for idx, out in enumerate(output_details):
        print(f"  [{idx}] name={out['name']} shape={out['shape']} dtype={out['dtype']}")

    # Create synthetic random input
    if len(input_details) == 0:
        print("FAIL: No input tensors found!", file=sys.stderr)
        return False

    input_shape = input_details[0]['shape']
    input_dtype = input_details[0]['dtype']

    # Generate random input matching expected shape
    if input_dtype == tf.float32:
        test_input = tf.random.normal(input_shape, dtype=tf.float32)
    elif input_dtype == tf.uint8:
        test_input = tf.random.uniform(input_shape, minval=0, maxval=256, dtype=tf.uint8)
    else:
        test_input = tf.random.normal(input_shape, dtype=tf.float32)

    print(f"\nSynthetic input shape: {test_input.shape}")

    # Run inference
    print("Running inference...")
    model.set_tensor(input_details[0]['index'], test_input.numpy())
    model.invoke()

    # Extract output
    output_data = model.get_tensor(output_details[0]['index'])

    print(f"\nOutput shape: {output_data.shape}")
    print(f"Output dtype: {output_data.dtype}")

    # Compute softmax-style confidence (assuming logits)
    logits = output_data.flatten()
    exp_logits = tf.exp(logits - tf.reduce_max(logits))
    probs = exp_logits / tf.reduce_sum(exp_logits)

    pred_label = int(tf.argmax(probs).numpy())
    confidence = float(probs[pred_label].numpy())

    # Find second-highest for margin calculation
    sorted_probs = tf.sort(probs, direction='DESCENDING')
    margin = float(sorted_probs[0].numpy() - sorted_probs[1].numpy())

    print(f"\n--- Inference Results ---")
    print(f"Logits shape:    {output_data.shape}")
    print(f"Predicted label: {pred_label}")
    print(f"Confidence:      {confidence:.4f} ({confidence*100:.1f}%)")
    print(f"Margin (top2):   {margin:.4f}")

    return True


def main():
    parser = argparse.ArgumentParser(
        description='Smoke test for TFLite flatbuffer models'
    )
    parser.add_argument(
        'model_path',
        help='Path to .tflite flatbuffer file'
    )
    parser.add_argument(
        '--verbose', '-v', action='store_true',
        help='Show full tensor details'
    )

    args = parser.parse_args()

    try:
        success = run_smoke_test(args.model_path)
        if success:
            print("\n[PASS] Inference completed without error.")
            sys.exit(0)
        else:
            print("\n[FAIL] Inference failed.", file=sys.stderr)
            sys.exit(1)
    except Exception as e:
        print(f"\n[FAIL] Exception: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()