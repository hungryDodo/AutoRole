#!/usr/bin/env python3
"""Validate Phase 4.16f artifacts (Float32 and any INT8 candidates)."""
import os, sys, json
sys.path.insert(0, '/home/appuser/projects/AutoRole')

artifact_dir = '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8'
model_path = os.path.join(artifact_dir, 'model.tflite')

print(f"=== Validating artifact at {artifact_dir} ===")

# Check file exists
assert os.path.exists(model_path), f"model.tflite not found at {model_path}"
with open(model_path, 'rb') as f:
    tflite_bytes = f.read()
print(f"model.tflite: {len(tflite_bytes)} bytes")

# Check magic bytes: TFLite FlatBuffer with size prefix
# Raw file: [4-byte size][TFL3][root_offset][flatbuffer body]
# Size prefix = 28 (includes the 4-byte size itself)
# TFL3 magic at byte offset 4
assert tflite_bytes[4:8] == b'TFL3', f"Invalid TFLite magic: {tflite_bytes[4:8]}"
print(f"Magic bytes: TFL3 at offset 4 (valid TFLite FlatBuffer with size prefix)")

# Load and validate with Interpreter
import tensorflow as tf
interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print(f"Input shape: {input_details[0]['shape']}, dtype: {input_details[0]['dtype']}")
print(f"Output shape: {output_details[0]['shape']}, dtype: {output_details[0]['dtype']}")

# Dummy invoke
import numpy as np
test_input = np.zeros(input_details[0]['shape'], dtype=np.float32)
interpreter.set_tensor(input_details[0]['index'], test_input)
interpreter.invoke()
output = interpreter.get_tensor(output_details[0]['index'])
print(f"Dummy invoke: output shape={output.shape}, sum={output.sum():.4f}")
assert output.shape == (1, 12), f"Wrong output shape: {output.shape}"
print("Dummy invoke: PASS")

# Check metadata
metadata_path = os.path.join(artifact_dir, 'metadata.json')
with open(metadata_path) as f:
    metadata = json.load(f)

print(f"\nMetadata:")
for k in ['trained', 'artifact_format', 'not_state_dict', 'dtype', 'quantization', 'val_accuracy', 'tflite_size_bytes']:
    print(f"  {k}: {metadata.get(k)}")

assert metadata['trained'] == True, "trained must be True"
assert metadata['artifact_format'] == 'tflite_flatbuffer', "must be tflite_flatbuffer"
assert metadata['not_state_dict'] == True, "must be not_state_dict"
print("\nValidation: PASS")

# Also validate model_data.cc matches model.tflite
cc_path = os.path.join(artifact_dir, 'model_data.cc')
with open(cc_path) as f:
    cc_content = f.read()
# Check size matches
import re
size_match = re.search(r'model_data_size\s*=\s*(\d+)', cc_content)
if size_match:
    cc_size = int(size_match.group(1))
    assert cc_size == len(tflite_bytes), f"model_data.cc size mismatch: cc={cc_size} actual={len(tflite_bytes)}"
    print(f"model_data.cc size matches: {cc_size}")

print("\n=== All validations PASSED ===")