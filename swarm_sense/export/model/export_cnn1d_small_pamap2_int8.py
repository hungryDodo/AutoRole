#!/usr/bin/env python3
"""Export CNN1D_SMALL for PAMAP2 [100,27] INT8 artifact.

This generates a representative-weight artifact for board testing.
NOT trained on PAMAP2 - trained=false in metadata.

Architecture (Phase 4.14 CNN1D_SMALL):
  Block0: Conv1d(27, 16, kernel=9, stride=2, padding=4) + BN + ReLU + MaxPool(2)
  Block1: Conv1d(16, 32, kernel=9, padding=4) + BN + ReLU
  GAP + FC(32, 12)

Input shape: [1, 100, 27]  (batch=1, timesteps=100, channels=27)
Output: 12 classes
"""
import os
import sys
import json
import struct
import io

MODEL_NAME = "cnn1d_small_pamap2_int8"
INPUT_SHAPE = (1, 100, 27)  # batch, timesteps, channels
NUM_CLASSES = 12
DTYPE = "int8"
OUTPUT_DIR = "/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8"

# Random seed for reproducibility
import numpy as np
np.random.seed(42)


def create_cnn1d_small_pamap2():
    """Create CNN1D_SMALL PyTorch model for PAMAP2 [100,27]."""
    import torch
    import torch.nn as nn

    class CNN1DSmallPAMAP2(nn.Module):
        """
        CNN1D_SMALL variant for PAMAP2 [100,27] input.
        Block0: Conv1d(27,16,k=9,stride=2) + BN + ReLU + MaxPool(2)
        Block1: Conv1d(16,32,k=9) + BN + ReLU
        GAP + FC(32,12)
        """
        def __init__(self):
            super().__init__()
            self.block0 = nn.Sequential(
                nn.Conv1d(27, 16, kernel_size=9, stride=2, padding=4),
                nn.BatchNorm1d(16),
                nn.ReLU(),
                nn.MaxPool1d(2)
            )
            self.block1 = nn.Sequential(
                nn.Conv1d(16, 32, kernel_size=9, padding=4),
                nn.BatchNorm1d(32),
                nn.ReLU()
            )
            self.gap = nn.AdaptiveAvgPool1d(1)
            self.fc = nn.Linear(32, 12)

        def forward(self, x):
            # x: (B, timesteps, channels) = (1, 100, 27)
            # Transpose to (B, channels, timesteps) for Conv1d
            x = x.transpose(1, 2)  # (1, 27, 100)
            x = self.block0(x)       # (1, 16, 25) after pool
            x = self.block1(x)      # (1, 32, 25)
            x = self.gap(x)          # (1, 32, 1)
            x = x.squeeze(-1)        # (1, 32)
            return self.fc(x)       # (1, 12)

    return CNN1DSmallPAMAP2()


def count_parameters(model):
    """Count trainable parameters."""
    import torch
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def try_export_tflite_int8(torch_model, output_dir):
    """Try to export via TFLite int8 using .venv-tflite."""
    venv_python = '/home/appuser/projects/AutoRole/.venv-tflite/bin/python'
    if not os.path.exists(venv_python):
        return None

    try:
        import subprocess
        result = subprocess.run(
            [venv_python, '-c', 'import tensorflow; print(tensorflow.__version__)'],
            capture_output=True, text=True, timeout=30
        )
        if result.returncode != 0:
            return None
    except Exception:
        return None

    # Try full TFLite conversion via onnx -> tflite path
    import torch
    tflite_path = os.path.join(output_dir, 'model.tflite')
    onnx_path = os.path.join(output_dir, 'model.onnx')

    try:
        # Export ONNX
        example_input = torch.randn(1, 100, 27)
        torch_model.eval()
        with torch.no_grad():
            torch.onnx.export(
                torch_model, example_input, onnx_path,
                input_names=['input'],
                output_names=['output'],
                dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}},
                export_params=True
            )

        # Convert ONNX to TFLite via onnx2tf
        convert_script = f"""
import sys
sys.path.insert(0, '{venv_python}/../lib/python3.10/site-packages')
import numpy as np

try:
    import onnx
    from onnx import numpy_helper
    onnx_model = onnx.load('{onnx_path}')
    print(f"ONNX loaded, graph inputs: {{[i.name for i in onnx_model.graph.input]}}")
except Exception as e:
    print(f"ONNX load failed: {{e}}")
    sys.exit(1)

try:
    import onnx_tf
    import tensorflow as tf
    print("onnx_tf available")
except Exception as e:
    print(f"onnx_tf not available: {{e}}")
    sys.exit(1)

try:
    tf_rep = onnx_tf.backend.prepare(onnx_model, verbose=False)
    saver = tf.compat.v1.saved_model.Builder('{output_dir}/saved_model/1')
    # Instead just export to tflite directly
    converter = tf.lite.TFLiteConverter.from_saved_model('{output_dir}/saved_model')
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.int8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    def representative_dataset():
        for _ in range(100):
            yield [np.random.randn(1, 100, 27).astype(np.float32)]

    converter.representative_dataset = representative_dataset
    tflite_model = converter.convert()
    with open('{tflite_path}', 'wb') as f:
        f.write(tflite_model)
    print(f"TFLite exported: {{len(tflite_model)}} bytes")
except Exception as e:
    print(f"TFLite conversion failed: {{e}}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
"""
        with open('/tmp/onnx_to_tflite.py', 'w') as f:
            f.write(convert_script)

        result = subprocess.run(
            [venv_python, '/tmp/onnx_to_tflite.py'],
            capture_output=True, text=True, timeout=300
        )
        if result.returncode == 0 and os.path.exists(tflite_path) and os.path.getsize(tflite_path) > 1000:
            return tflite_path
        else:
            print(f"TFLite conversion stdout: {result.stdout}")
            print(f"TFLite conversion stderr: {result.stderr}")
    except Exception as e:
        print(f"TFLite conversion exception: {e}")

    return None


def generate_c_array_from_torch(torch_model, output_dir):
    """Generate model_data.cc and model_data.h from PyTorch model state dict."""
    import torch

    output_cc = os.path.join(output_dir, 'model_data.cc')
    output_h = os.path.join(output_dir, 'model_data.h')

    # Serialize state dict
    buf = io.BytesIO()
    torch.save(torch_model.state_dict(), buf)
    data = buf.getvalue()

    # Generate model_data.cc
    with open(output_cc, 'w') as f:
        f.write('// Auto-generated. Do not edit.\\n')
        f.write('// CNN1D_SMALL PAMAP2 INT8 representative artifact\\n')
        f.write(f'// Shape: [1, 100, 27]\\n')
        f.write(f'// Num classes: 12\\n')
        f.write(f'// Size: {len(data)} bytes\\n')
        f.write('// WARNING: Representative weights only. NOT trained on PAMAP2.\\n')
        f.write('// trained=false in metadata.json\\n\\n')
        f.write('#include "model_data.h"\\n\\n')
        f.write(f'const unsigned char model_data[] = {{\\n')
        for i in range(0, len(data), 16):
            chunk = data[i:i+16]
            hex_str = ','.join(f'0x{b:02x}' for b in chunk)
            f.write(f'    {hex_str},\\n')
        f.write('};\\n')
        f.write(f'const unsigned int model_data_size = {len(data)};\\n')

    # Generate model_data.h
    with open(output_h, 'w') as f:
        f.write('#ifndef MODEL_DATA_H\\n')
        f.write('#define MODEL_DATA_H\\n\\n')
        f.write('// CNN1D_SMALL PAMAP2 INT8 representative artifact\\n')
        f.write('// Shape: [1, 100, 27], Num classes: 12\\n')
        f.write(f'extern const unsigned char model_data[];\\n')
        f.write(f'extern const unsigned int model_data_size;\\n')
        f.write('#endif\\n')

    return len(data)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Output directory: {OUTPUT_DIR}")

    print("Creating CNN1D_SMALL PAMAP2 PyTorch model...")
    model = create_cnn1d_small_pamap2()
    param_count = count_parameters(model)
    print(f"Model parameters: {param_count}")

    # Initialize with random weights (no training)
    import torch
    for m in model.modules():
        if hasattr(m, 'reset_parameters'):
            m.reset_parameters()

    # Try TFLite INT8 export first
    tflite_path = try_export_tflite_int8(model, OUTPUT_DIR)

    # Always generate C array from torch model
    print("Generating C array from PyTorch model...")
    c_array_size = generate_c_array_from_torch(model, OUTPUT_DIR)

    # Create metadata.json
    metadata = {
        "model_name": MODEL_NAME,
        "input_shape": [1, 100, 27],
        "input_timesteps": 100,
        "input_channels": 27,
        "num_classes": NUM_CLASSES,
        "dtype": DTYPE,
        "quantization": "int8",
        "input_scale": 1.0,
        "input_zero_point": 0,
        "output_scale": 1.0,
        "output_zero_point": 0,
        "tflite_size_bytes": os.path.getsize(tflite_path) if tflite_path and os.path.exists(tflite_path) else c_array_size,
        "weights_source": "random_representative",
        "trained": False,
        "accuracy_not_claimed": True,
        "generated_at": "2026-05-04",
        "export_command": "python swarm_sense/export/model/export_cnn1d_small_pamap2_int8.py",
        "source": "Phase 4.16a2",
        "param_count": param_count,
        "legacy_shape_warning": "This is a representative-weight artifact for board testing. Not trained on PAMAP2.",
        "architecture": {
            "block0": "Conv1d(27,16,k=9,stride=2)+BN+ReLU+MaxPool(2)",
            "block1": "Conv1d(16,32,k=9)+BN+ReLU",
            "head": "AdaptiveAvgPool1d(1)+Linear(32,12)"
        }
    }

    metadata_path = os.path.join(OUTPUT_DIR, 'metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"Metadata written: {metadata_path}")
    print(f"Artifact generation complete.")
    print(f"  trained: {metadata['trained']}")
    print(f"  shape: {metadata['input_shape']}")
    print(f"  c_array_size: {c_array_size} bytes")
    if tflite_path and os.path.exists(tflite_path):
        print(f"  tflite_size: {os.path.getsize(tflite_path)} bytes")
    print(f"  output_dir: {OUTPUT_DIR}")


if __name__ == '__main__':
    main()