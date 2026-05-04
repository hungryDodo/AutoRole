#!/usr/bin/env python3
"""
Validate TFLite artifact metadata and structure.
"""
import os, sys, json, argparse

def validate_artifact(artifact_dir, expected_shape=(1,100,27)):
    """Validate artifact directory."""
    print(f"Validating: {artifact_dir}")

    metadata_path = os.path.join(artifact_dir, 'metadata.json')
    if not os.path.exists(metadata_path):
        print("ERROR: metadata.json not found")
        return {"valid": False, "error": "metadata.json not found"}

    with open(metadata_path) as f:
        metadata = json.load(f)

    print(f"Model name: {metadata.get('model_name', 'UNKNOWN')}")
    print(f"Input shape: {metadata.get('input_shape', 'UNKNOWN')}")
    print(f"Trained: {metadata.get('trained', 'UNKNOWN')}")
    print(f"Weights source: {metadata.get('weights_source', 'UNKNOWN')}")

    errors = []

    # Check shape
    if metadata.get('input_timesteps') != 100:
        errors.append(f"Expected 100 timesteps, got {metadata.get('input_timesteps')}")
    if metadata.get('input_channels') != 27:
        errors.append(f"Expected 27 channels, got {metadata.get('input_channels')}")

    # Check model_data.cc exists
    cc_path = os.path.join(artifact_dir, 'model_data.cc')
    h_path = os.path.join(artifact_dir, 'model_data.h')

    if os.path.exists(cc_path):
        print(f"model_data.cc: {os.path.getsize(cc_path)} bytes")
    else:
        errors.append("model_data.cc not found")

    if os.path.exists(h_path):
        print(f"model_data.h: exists")
    else:
        errors.append("model_data.h not found")

    # Check legacy warning
    if metadata.get('trained') == False:
        print("WARNING: Artifact is NOT trained - board latency test valid, accuracy claim NOT valid")

    if errors:
        print("ERRORS:")
        for e in errors:
            print(f"  - {e}")
        return {"valid": False, "errors": errors}

    print("Validation: PASS")
    return {"valid": True, "metadata": metadata}

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifact-dir',
                        default='/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8')
    parser.add_argument('--out',
                        default='/home/appuser/projects/AutoRole/docs/planning/phase4_16a2_workstreams/artifact_validation/validation_report.json')
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    result = validate_artifact(args.artifact_dir)

    with open(args.out, 'w') as f:
        json.dump(result, f, indent=2)

    print(f"Report written to: {args.out}")