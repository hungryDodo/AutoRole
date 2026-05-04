"""TFLite environment tests for Phase 4.16d."""
import os, subprocess

def test_venv_tflite_exists():
    venv = '/home/appuser/projects/AutoRole/.venv-tflite/bin/python'
    assert os.path.exists(venv), f".venv-tflite not found at {venv}"
    print(f".venv-tflite: {venv}")

def test_tensorflow_available():
    result = subprocess.run(
        ['/home/appuser/projects/AutoRole/.venv-tflite/bin/python', '-c',
         'import tensorflow as tf; print(tf.__version__)'],
        capture_output=True, text=True)
    assert result.returncode == 0, f"TensorFlow import failed: {result.stderr}"
    print(f"TensorFlow: {result.stdout.strip()}")

def test_tflite_converter_available():
    result = subprocess.run(
        ['/home/appuser/projects/AutoRole/.venv-tflite/bin/python', '-c',
         'import tensorflow as tf; print(hasattr(tf.lite, "TFLiteConverter"))'],
        capture_output=True, text=True)
    assert result.returncode == 0, f"TFLiteConverter check failed: {result.stderr}"
    assert 'True' in result.stdout, "TFLiteConverter not available"
    print("TFLiteConverter: available")

def test_tflite_interpreter_available():
    result = subprocess.run(
        ['/home/appuser/projects/AutoRole/.venv-tflite/bin/python', '-c',
         'import tensorflow as tf; print(hasattr(tf.lite, "Interpreter"))'],
        capture_output=True, text=True)
    assert result.returncode == 0, f"Interpreter check failed: {result.stderr}"
    assert 'True' in result.stdout, "Interpreter not available"
    print("TFLite.Interpreter: available")

if __name__ == "__main__":
    test_venv_tflite_exists()
    test_tensorflow_available()
    test_tflite_converter_available()
    test_tflite_interpreter_available()
    print("TFLite environment OK")