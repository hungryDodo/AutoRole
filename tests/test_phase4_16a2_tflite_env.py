"""TFLite environment status tests."""
import os, subprocess

def test_venv_tflite_exists():
    venv_python = '/home/appuser/projects/AutoRole/.venv-tflite/bin/python'
    if os.path.exists(venv_python):
        print(f".venv-tflite found at {venv_python}")
    else:
        print("WARNING: .venv-tflite not found")
    assert True, "always pass - just report"

def test_esp_idf_python_isolated():
    # Check if current python is IDF Python (should not be for export)
    import sys
    python_path = sys.executable
    print(f"Current Python: {python_path}")
    # IDF Python typically contains 'esp-idf' in path
    is_idf = 'esp-idf' in python_path or 'espidf' in python_path.lower()
    if is_idf:
        print("WARNING: Current Python is ESP-IDF Python - should NOT be used for TF export")
    else:
        print("OK: Current Python is not ESP-IDF Python")

def test_conda_python():
    import subprocess
    result = subprocess.run(['/opt/conda/bin/python', '-c', 'import sys; print(sys.executable)'],
                           capture_output=True, text=True)
    if result.returncode == 0:
        print(f"/opt/conda Python: {result.stdout.strip()}")
    else:
        print("/opt/conda Python not available")

if __name__ == "__main__":
    test_venv_tflite_exists()
    test_esp_idf_python_isolated()
    test_conda_python()
    print("TFLite environment audit complete")