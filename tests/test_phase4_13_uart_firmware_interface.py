"""Phase 4.13 UART firmware interface tests."""
import os, sys
sys.path.insert(0, '/home/appuser/projects/AutoRole')

def test_header_exists():
    path = "/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_sensor_input/include/swarmsense_sensor_input.h"
    assert os.path.exists(path), f"Header not found: {path}"
    with open(path) as f:
        content = f.read()
    assert "INPUT_BACKEND_SYNTHETIC" in content
    assert "INPUT_BACKEND_UART" in content
    print("Header exists with backend enum")

def test_cnn1d_shape_constants():
    path = "/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_sensor_input/include/swarmsense_sensor_input.h"
    with open(path) as f:
        content = f.read()
    assert "CNN1D_SMALL_TIMESTEPS" in content
    assert "CNN1D_SMALL_CHANNELS" in content
    assert "100" in content  # timesteps
    assert "27" in content   # channels
    print("CNN1D_SMALL shape [100, 27] defined")

def test_wire_format_constants():
    path = "/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_sensor_input/include/swarmsense_sensor_input.h"
    with open(path) as f:
        content = f.read()
    assert "UART_FRAME_MAGIC" in content
    assert "0x5345" in content  # magic value
    assert "CRC" in content or "crc" in content.lower()
    print("Wire format constants defined")

def test_no_com_ports_in_header():
    path = "/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_sensor_input/include/swarmsense_sensor_input.h"
    with open(path) as f:
        content = f.read()
    assert "COM" not in content
    assert "/dev/tty" not in content
    print("No hardcoded COM ports")

if __name__ == "__main__":
    test_header_exists()
    test_cnn1d_shape_constants()
    test_wire_format_constants()
    test_no_com_ports_in_header()
    print("All UART firmware interface tests passed")