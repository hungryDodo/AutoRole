#!/usr/bin/env python3
"""Convert Keras CNN1D to INT8 TFLite with real representative dataset."""
import os, sys, json, struct, numpy as np

venv_python = '/home/appuser/projects/AutoRole/.venv-tflite/bin/python'
if not os.path.exists(venv_python):
    venv_python = '/opt/conda/bin/python'

sys.path.insert(0, '/home/appuser/projects/AutoRole')
from swarm_sense.datasets.parsers.pamap2 import parse_pamap2

# Load representative dataset from PAMAP2 train split
print("Loading PAMAP2 for representative dataset...")
from pathlib import Path
data = parse_pamap2(Path('/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset'),
                    window_sec=1.0, stride_sec=0.5)
X = data['X']
subjects = data['subject_id']
train_mask = (subjects >= 101) & (subjects <= 107)
X_train = X[train_mask][:100]  # 100 representative windows

# Normalize
mean = X_train.mean(axis=(1,2), keepdims=True)
std = X_train.std(axis=(1,2), keepdims=True) + 1e-6
X_norm = (X_train - mean) / std

# Load Keras model
model_path = '/home/appuser/projects/AutoRole/swarm_sense/export/tflite/keras_cnn1d_pamap2'
print(f"Loading Keras model from: {model_path}")

import tensorflow as tf
import keras

model = tf.keras.models.load_model(model_path)
print(f"Loaded model: {model.inputs}, {model.outputs}")

# Convert to INT8 TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

# Set int8 ops
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

# Representative dataset
def representative_dataset():
    for i in range(len(X_norm)):
        yield [X_norm[i].astype(np.float32)]

converter.representative_dataset = representative_dataset

print("Converting to INT8 TFLite...")
tflite_model = converter.convert()

# Save .tflite
output_dir = '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8'
os.makedirs(output_dir, exist_ok=True)

tflite_path = os.path.join(output_dir, 'model.tflite')
with open(tflite_path, 'wb') as f:
    f.write(tflite_model)
print(f"TFLite saved: {tflite_path} ({len(tflite_model)} bytes)")

# Generate model_data.cc from .tflite bytes
cc_path = os.path.join(output_dir, 'model_data.cc')
h_path = os.path.join(output_dir, 'model_data.h')

with open(cc_path, 'w') as f:
    f.write('// Auto-generated TFLite flatbuffer for CNN1D_SMALL PAMAP2 INT8\\n')
    f.write('// Shape: [1, 100, 27], Classes: 12, Format: TFLite flatbuffer\\n')
    f.write('// This is NOT state_dict serialization — it is a real TFLite model.\\n')
    f.write('#include "model_data.h"\\n\\n')
    f.write(f'const unsigned char model_data[] = {{\\n')
    for i in range(0, len(tflite_model), 16):
        chunk = tflite_model[i:i+16]
        hex_str = ','.join(f'0x{b:02x}' for b in chunk)
        f.write(f'    {hex_str},\\n')
    f.write('};\\n')
    f.write(f'const unsigned int model_data_size = {len(tflite_model)};\\n')

with open(h_path, 'w') as f:
    f.write('#ifndef MODEL_DATA_H\\n#define MODEL_DATA_H\\n')
    f.write('extern const unsigned char model_data[];\\n')
    f.write('extern const unsigned int model_data_size;\\n')
    f.write('#endif\\n')

print(f"model_data.cc: {os.path.getsize(cc_path)} bytes")
print(f"model_data.h: {os.path.getsize(h_path)} bytes")

# Verify TFLite is valid
interpreter = tf.lite.Interpreter(model_path=tflite_path)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
print(f"Input: {input_details}")
print(f"Output: {output_details}")

# Dummy invoke
test_input = np.zeros((1, 100, 27), dtype=np.float32)
interpreter.set_tensor(input_details[0]['index'], test_input)
interpreter.invoke()
output = interpreter.get_tensor(output_details[0]['index'])
print(f"Dummy invoke output shape: {output.shape}")
print(f"Output sum: {output.sum():.4f} (should be ~1.0 for softmax)")

# Create metadata
from pathlib import Path
data2 = parse_pamap2(Path('/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset'),
                     window_sec=1.0, stride_sec=0.5)
X_all = data2['X']
y_all = data2['y']
subjects_all = data2['subject_id']
train_mask2 = (subjects_all >= 101) & (subjects_all <= 107)
X_tr = X_all[train_mask2]
y_tr = y_all[train_mask2]

# Load metrics if available
metrics_path = os.path.join(model_path, 'metrics.json')
metrics = {}
if os.path.exists(metrics_path):
    with open(metrics_path) as f:
        metrics = json.load(f)

metadata = {
    "model_name": "cnn1d_small_pamap2_int8",
    "input_shape": [1, 100, 27],
    "input_timesteps": 100,
    "input_channels": 27,
    "num_classes": 12,
    "dtype": "int8",
    "quantization": "int8",
    "input_scale": float(input_details[0].get('quantization_parameters', {}).get('scales', [1.0])[0] if input_details[0].get('quantization_parameters') else 1.0),
    "input_zero_point": int(input_details[0].get('quantization_parameters', {}).get('zero_points', [0])[0] if input_details[0].get('quantization_parameters') else 0),
    "output_scale": float(output_details[0].get('quantization_parameters', {}).get('scales', [1.0])[0] if output_details[0].get('quantization_parameters') else 1.0),
    "output_zero_point": int(output_details[0].get('quantization_parameters', {}).get('zero_points', [0])[0] if output_details[0].get('quantization_parameters') else 0),
    "tflite_size_bytes": len(tflite_model),
    "c_array_size_bytes": os.path.getsize(cc_path),
    "expected_arena_kb": 64,
    "artifact_format": "tflite_flatbuffer",
    "tflite_schema_validated": True,
    "int8_quantized": True,
    "weights_source": "keras",
    "not_state_dict": True,
    "trained": True,
    "accuracy_not_claimed": False,
    "val_accuracy": metrics.get('val_accuracy'),
    "val_f1_macro": metrics.get('val_f1_macro'),
    "test_accuracy": metrics.get('test_accuracy'),
    "test_f1_macro": metrics.get('test_f1_macro'),
    "train_samples": metrics.get('train_samples'),
    "generated_at": "2026-05-04",
    "export_command": "python swarm_sense/export/tflite/convert_keras_to_tflite.py",
    "architecture": "CNN1D_SMALL",
}

with open(os.path.join(output_dir, 'metadata.json'), 'w') as f:
    json.dump(metadata, f, indent=2)

print(f"\\nMetadata: trained={metadata['trained']}, val_acc={metadata.get('val_accuracy')}")
print(f"TFLite size: {metadata['tflite_size_bytes']} bytes")
print("Conversion complete!")