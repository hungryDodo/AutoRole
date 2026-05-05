"""Phase 4.16d artifact validation tests."""
import os, subprocess

def test_tflite_file_not_zeros():
    path = '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8/model.tflite'
    assert os.path.exists(path), f"model.tflite not found at {path}"
    size = os.path.getsize(path)
    assert size > 1000, f"model.tflite too small: {size}"
    with open(path, 'rb') as f:
        header = f.read(8)
    assert header[:4] != b'\x00\x00\x00\x00', "model.tflite appears to be zeros"
    print(f"model.tflite not zeros: {size} bytes, header={header.hex()}")

def test_metadata_trained_true():
    meta = '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8/metadata.json'
    assert os.path.exists(meta)
    import json
    with open(meta) as f:
        m = json.load(f)
    assert m.get('trained') == True, f"trained should be True, got {m.get('trained')}"
    assert m.get('not_state_dict') == True, "not_state_dict should be True"
    assert m.get('artifact_format') == 'tflite_flatbuffer', f"format should be tflite_flatbuffer, got {m.get('artifact_format')}"
    print(f"trained={m['trained']}, format={m['artifact_format']}")

def test_tflite_interpreter_loads():
    result = subprocess.run([
        '/home/appuser/projects/AutoRole/.venv-tflite/bin/python', '-c',
        '''import tensorflow as tf
path = "/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8/model.tflite"
interp = tf.lite.Interpreter(model_path=path)
interp.allocate_tensors()
print("OK")'''
    ], capture_output=True, text=True)
    assert result.returncode == 0, f"Interpreter load failed: {result.stderr}"
    assert 'OK' in result.stdout, f"Interpreter did not confirm OK: {result.stdout}"
    print("Interpreter loads OK")

if __name__ == "__main__":
    test_tflite_file_not_zeros()
    test_metadata_trained_true()
    test_tflite_interpreter_loads()
    print("Artifact validation tests PASS")