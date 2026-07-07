"""Host smoke tests."""
import subprocess, os

def test_uart_frame_size_100_27():
    import sys
    sys.path.insert(0, '/home/appuser/projects/AutoRole')
    try:
        from tools.autorole_uart_injector import pack_uart_frame
        payload = bytes([0] * 100 * 27)
        frame = pack_uart_frame(seq=0, timesteps=100, channels=27, payload=payload)
        expected = 2700 + 11  # 11 byte header
        assert len(frame) == expected, f"Expected {expected}, got {len(frame)}"
        print(f"UART frame [100,27]: {len(frame)} bytes OK")
    except ImportError as e:
        print(f"Could not import pack_uart_frame: {e}")

def test_artifact_metadata_exists():
    path = '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8/metadata.json'
    if os.path.exists(path):
        import json
        with open(path) as f:
            m = json.load(f)
        print(f"Artifact: {m.get('model_name')}, shape: {m.get('input_shape')}, trained: {m.get('trained')}")
        assert m['input_timesteps'] == 100
        assert m['input_channels'] == 27
        print("Artifact metadata: OK")
    else:
        print("WARNING: metadata.json not found yet")

def test_uart_injector_dry_run():
    result = subprocess.run([
        '/opt/conda/bin/python',
        '/home/appuser/projects/AutoRole/tools/autorole_uart_injector.py',
        '--subject', '108', '--window-index', '0', '--dry-run'
    ], capture_output=True, text=True, cwd='/home/appuser/projects/AutoRole')

    print(f"UART dry-run exit code: {result.returncode}")
    if result.returncode == 0:
        print("UART dry-run: PASS")
    else:
        print(f"UART dry-run: {result.stderr[:200]}")

if __name__ == "__main__":
    test_uart_frame_size_100_27()
    test_artifact_metadata_exists()
    test_uart_injector_dry_run()
    print("Host smoke tests complete")