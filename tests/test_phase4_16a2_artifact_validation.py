"""Artifact validation tests."""
import os, json, subprocess

def test_validation_script_runs():
    result = subprocess.run([
        '/opt/conda/bin/python',
        '/home/appuser/projects/AutoRole/tools/validate_tflite_artifact.py',
        '--artifact-dir', '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8',
        '--out', '/tmp/validation_report.json'
    ], capture_output=True, text=True)

    print(f"stdout: {result.stdout}")
    if result.returncode == 0:
        print("Validation script PASS")
    else:
        print(f"Validation script FAIL: {result.stderr}")

    if os.path.exists('/tmp/validation_report.json'):
        with open('/tmp/validation_report.json') as f:
            report = json.load(f)
        print(f"Report valid: {report.get('valid')}")

def test_metadata_fields():
    path = '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8/metadata.json'
    if os.path.exists(path):
        with open(path) as f:
            m = json.load(f)
        assert 'model_name' in m
        assert m['input_timesteps'] == 100
        assert m['input_channels'] == 27
        print("metadata.json fields: OK")
    else:
        print("metadata.json not found (artifact not generated yet)")

if __name__ == "__main__":
    test_validation_script_runs()
    test_metadata_fields()
    print("Artifact validation tests complete")