#!/usr/bin/env python3
"""Estimate memory footprint for random-weight TFLite models.

Outputs a text summary with:
- Parameter count
- Flatbuffer size estimate
- Input/output tensor bytes
- Arena placeholder estimate for TFLM

Usage:
    python estimate_model_memory.py --model dscnn --input-shape 128 9 --num-classes 8
"""

import argparse
import numpy as np

# Check TF availability - graceful degradation
TF_AVAILABLE = False
tf = None
try:
    import tensorflow as tf
    TF_AVAILABLE = True
    tf = tf
except ImportError:
    pass

# Architecture configs (hardcoded — no TF needed for estimates)
ARCH_CONFIGS = {
    'ds_cnn': {
        'depthwise_params': lambda n_in, cin, cm: cin * 3 * 3 * cm,   # DWConv2D kernel
        'depthwise_bias':   lambda n_in, cin, cm: cm,
        'pointwise_params': lambda n_in, cin, cm: cin * cm * 8,         # 1x1 conv to num_classes
        'pointwise_bias':   lambda n_in, cin, cm: 8,
        # BN params: 4 per channel (gamma, beta, mean, var)
        'bn1_params':       lambda n_in, cin, cm: 4 * cin,
        'bn2_params':       lambda n_in, cin, cm: 4 * 8,
    },
    'mlp': {
        'dense1_params':    lambda n_in, cin, n_out: n_in * 64 + 64,   # weights + bias
        'dense2_params':    lambda n_in, cin, n_out: 64 * 8 + 8,
    },
    'cnn1d': {
        'conv1_params':     lambda n_in, cin, n_out: 7 * cin * 16 + 16,  # kernel * in_ch * out_ch + bias
        'conv2_params':     lambda n_in, cin, n_out: 5 * 16 * 32 + 32,
        'dense_params':     lambda n_in, cin, n_out: 32 * 8 + 8,
    }
}


def estimate_dscnn(input_shape, num_classes):
    """Estimate DS-CNN parameter count and memory."""
    seq_len, channels = input_shape

    # DWConv2D: (3*3*channels)*channels  (depth_multiplier=1)
    dw_params = channels * 3 * 3 * channels
    # BN after DW: 4 * channels
    bn1_params = 4 * channels
    # Pointwise: 1*1*channels*num_classes
    pw_params = channels * num_classes
    # BN after PW: 4 * num_classes
    bn2_params = 4 * num_classes

    total_params = dw_params + bn1_params + pw_params + bn2_params

    # Flatbuffer overhead: params * 4 bytes (float32) + ~10% schema overhead
    flatbuffer_bytes = int(total_params * 4 * 1.10)

    # Arena estimate: per-layer temp buffers
    # TFLM arena is workspace for intermediate activations
    arena = 1024  # minimum viable

    return {
        'model_name': 'dscnn_random',
        'architecture': 'ds_cnn',
        'input_shape': list(input_shape),
        'num_classes': num_classes,
        'param_count': total_params,
        'flatbuffer_bytes': flatbuffer_bytes,
        'input_bytes': seq_len * channels * 4,      # float32 input
        'output_bytes': num_classes * 4,             # float32 logits
        'arena_estimate_bytes': arena,
    }


def estimate_mlp(input_shape, num_classes):
    """Estimate MLP parameter count and memory."""
    flat_dim = np.prod(input_shape).item()

    dense1_params = flat_dim * 64 + 64    # weights + bias
    dense2_params = 64 * num_classes + num_classes

    total_params = dense1_params + dense2_params

    flatbuffer_bytes = int(total_params * 4 * 1.10)

    arena = 2048  # larger for big matmuls

    return {
        'model_name': 'mlp_random',
        'architecture': 'mlp',
        'input_shape': list(input_shape),
        'num_classes': num_classes,
        'param_count': total_params,
        'flatbuffer_bytes': flatbuffer_bytes,
        'input_bytes': flat_dim * 4,
        'output_bytes': num_classes * 4,
        'arena_estimate_bytes': arena,
    }


def estimate_cnn1d(input_shape, num_classes):
    """Estimate CNN1D parameter count and memory."""
    seq_len, channels = input_shape

    # Conv1D(16, kernel=7): 7*channels*16 + 16
    conv1_params = 7 * channels * 16 + 16
    # Conv1D(32, kernel=5): 5*16*32 + 32
    conv2_params = 5 * 16 * 32 + 32
    # Dense: 32*num_classes + num_classes
    dense_params = 32 * num_classes + num_classes

    total_params = conv1_params + conv2_params + dense_params

    flatbuffer_bytes = int(total_params * 4 * 1.10)

    arena = 1536

    return {
        'model_name': 'cnn1d_random',
        'architecture': 'cnn1d',
        'input_shape': list(input_shape),
        'num_classes': num_classes,
        'param_count': total_params,
        'flatbuffer_bytes': flatbuffer_bytes,
        'input_bytes': seq_len * channels * 4,
        'output_bytes': num_classes * 4,
        'arena_estimate_bytes': arena,
    }


def main():
    parser = argparse.ArgumentParser(description='Estimate TFLite model memory footprint')
    parser.add_argument(
        '--model', required=True,
        choices=['ds_cnn', 'mlp', 'cnn1d', 'dscnn', 'cnn1d'],
        help='Model architecture'
    )
    parser.add_argument(
        '--input-shape', nargs=2, type=int, default=[128, 9],
        metavar=('SEQ_LEN', 'CHANNELS'),
        help='Input shape (default: 128 9)'
    )
    parser.add_argument(
        '--num-classes', type=int, default=8,
        help='Number of output classes (default: 8)'
    )
    parser.add_argument(
        '--verbose', action='store_true',
        help='Show detailed breakdown'
    )

    args = parser.parse_args()

    # Normalize architecture name
    arch_map = {'dscnn': 'ds_cnn', 'cnn1d': 'cnn1d'}
    arch = arch_map.get(args.model, args.model)

    input_shape = tuple(args.input_shape)

    if arch == 'ds_cnn':
        est = estimate_dscnn(input_shape, args.num_classes)
    elif arch == 'mlp':
        est = estimate_mlp(input_shape, args.num_classes)
    elif arch == 'cnn1d':
        est = estimate_cnn1d(input_shape, args.num_classes)
    else:
        print(f"ERROR: Unknown architecture: {arch}", file=sys.stderr)
        import sys
        sys.exit(1)

    print("=" * 60)
    print(f"  Model Memory Estimate — {est['model_name']}")
    print("=" * 60)
    print(f"  Architecture:        {est['architecture']}")
    print(f"  Input shape:         {est['input_shape']}")
    print(f"  Num classes:         {est['num_classes']}")
    print("-" * 60)
    print(f"  Parameter count:     {est['param_count']:,}")
    print(f"  Flatbuffer size:     {est['flatbuffer_bytes']:,} bytes  (~{est['flatbuffer_bytes']/1024:.1f} KB)")
    print(f"  Input tensor:        {est['input_bytes']:,} bytes  (~{est['input_bytes']/1024:.2f} KB)")
    print(f"  Output tensor:       {est['output_bytes']:,} bytes")
    print(f"  Arena placeholder:   {est['arena_estimate_bytes']:,} bytes  (~{est['arena_estimate_bytes']/1024:.1f} KB)")
    print("=" * 60)

    if args.verbose:
        print("\nBreakdown:")
        if arch == 'ds_cnn':
            channels = input_shape[1]
            dw = channels * 3 * 3 * channels
            pw = channels * est['num_classes']
            bn1 = 4 * channels
            bn2 = 4 * est['num_classes']
            print(f"  DWConv2D kernel:    {dw:,} bytes")
            print(f"  BN1 (gamma/beta/m/v): {bn1:,} bytes")
            print(f"  Pointwise 1x1:     {pw:,} bytes")
            print(f"  BN2 (gamma/beta/m/v): {bn2:,} bytes")
        elif arch == 'mlp':
            flat_dim = np.prod(input_shape).item()
            d1 = flat_dim * 64
            d2 = 64 * est['num_classes']
            print(f"  Dense1 weights:     {d1:,} bytes")
            print(f"  Dense2 weights:     {d2:,} bytes")

    # Memory constraint check
    if est['param_count'] > 150_000:
        print(f"\nWARNING: {est['param_count']:,} params EXCEEDS 150K ESP32-S3 limit!")
    else:
        print(f"\nOK: {est['param_count']:,} params within 150K limit.")

    if TF_AVAILABLE:
        print(f"\n[TensorFlow {tf.__version__} available — can export for real]")
    else:
        print(f"\n[TensorFlow not available — estimates only]")


if __name__ == '__main__':
    main()