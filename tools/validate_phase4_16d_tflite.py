#!/usr/bin/env python3
"""Validate Phase 4.16d TFLite artifact."""
import os, sys, json, struct

def validate_artifact(artifact_dir):
    print(f"Validating: {artifact_dir}")

    # Check metadata
    meta_path = os.path.join(artifact_dir, 'metadata.json')
    if not os.path.exists(meta_path):
        print("ERROR: metadata.json not found")
        return {"valid": False, "error": "metadata.json not found"}

    with open(meta_path) as f:
        m = json.load(f)

    print(f"Model: {m.get('model_name')}")
    print(f"Trained: {m.get('trained')}")
    print(f"Artifact format: {m.get('artifact_format')}")
    print(f"TFLite schema validated: {m.get('tflite_schema_validated')}")
    print(f"not_state_dict: {m.get('not_state_dict')}")

    errors = []

    # Check shape
    if m.get('input_timesteps') != 100:
        errors.append(f"Expected 100 timesteps, got {m.get('input_timesteps')}")
    if m.get('input_channels') != 27:
        errors.append(f"Expected 27 channels, got {m.get('input_channels')}")

    # Check format
    if m.get('artifact_format') == 'state_dict':
        errors.append("FAIL: artifact_format is 'state_dict' - not a real TFLite")
    if not m.get('not_state_dict'):
        errors.append("FAIL: not_state_dict is False")

    # Check model.tflite exists and is valid
    tflite_path = os.path.join(artifact_dir, 'model.tflite')
    if not os.path.exists(tflite_path):
        errors.append("model.tflite not found")
    else:
        size = os.path.getsize(tflite_path)
        print(f"model.tflite: {size} bytes")
        if size < 1000:
            errors.append(f"model.tflite too small ({size} bytes) - likely placeholder")

        # Check first bytes (TFLite flatbuffer magic is 0x54 0x46 0x4c 0x57 'TFLW')
        with open(tflite_path, 'rb') as f:
            header = f.read(8)
        print(f"First bytes: {header.hex()}")
        if header[:4] == b'\x00\x00\x00\x00' or header[:4] == bytes(4):
            errors.append("FAIL: model.tflite appears to be all zeros")

        # Try loading with TFLite Interpreter
        try:
            import tensorflow as tf
            interp = tf.lite.Interpreter(model_path=tflite_path)
            interp.allocate_tensors()
            inp = interp.get_input_details()
            out = interp.get_output_details()
            print(f"Interpreter loaded OK: input={inp}, output={out}")

            # Dummy invoke
            import numpy as np
            test_input = np.zeros((1, 100, 27), dtype=np.float32)
            if inp[0]['dtype'] in (np.int8, np.uint8):
                scale = inp[0].get('quantization_parameters', {}).get('scales', [1.0])[0]
                zp = inp[0].get('quantization_parameters', {}).get('zero_points', [0])[0]
                test_input_q = (test_input / scale + zp).astype(np.int8)
            else:
                test_input_q = test_input
            interp.set_tensor(inp[0]['index'], test_input_q)
            interp.invoke()
            output = interp.get_tensor(out[0]['index'])
            print(f"Dummy invoke: output shape={output.shape}, sum={output.sum():.4f}")
        except Exception as e:
            errors.append(f"Interpreter error: {e}")

    # Check model_data.cc
    cc_path = os.path.join(artifact_dir, 'model_data.cc')
    if os.path.exists(cc_path):
        cc_size = os.path.getsize(cc_path)
        print(f"model_data.cc: {cc_size} bytes")
        if m.get('c_array_size_bytes') and cc_size != m['c_array_size_bytes']:
            # This is ok, model_data.cc includes source code overhead
            pass
    else:
        errors.append("model_data.cc not found")

    # Check trained flag
    if not m.get('trained'):
        errors.append("trained=false - not acceptable for board test")

    if errors:
        print("\nERRORS:")
        for e in errors:
            print(f"  - {e}")
        return {"valid": False, "errors": errors, "metadata": m}

    print("\nValidation: PASS")
    return {"valid": True, "metadata": m}

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifact-dir',
                        default='/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8')
    parser.add_argument('--out',
                        default='/home/appuser/projects/AutoRole/docs/planning/phase4_16d_workstreams/artifact_validation/validation_report.json')
    args = parser.parse_args()

    import os
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    result = validate_artifact(args.artifact_dir)

    with open(args.out, 'w') as f:
        json.dump(result, f, indent=2)

    print(f"Report: {args.out}")