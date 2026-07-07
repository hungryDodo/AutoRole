"""Phase 4.13 host injector tests."""
import os, sys, struct
sys.path.insert(0, '/home/appuser/projects/AutoRole')

def test_uart_frame_packing():
    from tools.autorole_uart_injector import pack_uart_frame, UART_MAGIC, UART_VERSION

    dummy_payload = bytes([0] * 2700)  # 100 * 27
    frame = pack_uart_frame(seq=0, timesteps=100, channels=27, payload=dummy_payload)

    assert len(frame) > 16, f"Frame too small: {len(frame)}"
    import struct
    magic, version = struct.unpack('>HB', frame[:3])
    assert magic == UART_MAGIC, f"Wrong magic: {magic:04x}"
    assert version == UART_VERSION, f"Wrong version: {version}"
    print(f"Frame packing OK: {len(frame)} bytes")

def test_payload_size_for_cnn1d():
    """CNN1D_SMALL [100, 27] = 2700 bytes int8."""
    from tools.autorole_uart_injector import pack_uart_frame

    payload = bytes([0] * 100 * 27)
    frame = pack_uart_frame(seq=0, timesteps=100, channels=27, payload=payload)
    # Header: magic(2) + version(1) + seq(2) + len(2) + payload(2700) + crc(4) = 2711
    # actual header layout from Firmware-UART-Hardening-Agent fix
    assert len(frame) == 2700 + 11, f"Unexpected frame size: {len(frame)} (expected 2711)"
    print(f"Payload size OK: 2700 bytes + 11 bytes overhead = {len(frame)}")

def test_crc_mismatch_detection():
    """Verify we can detect CRC mismatches."""
    from tools.autorole_uart_injector import compute_crc32

    data = b'test data'
    crc = compute_crc32(data)
    # Corrupt data
    corrupted = b'test datum'
    crc_corrupted = compute_crc32(corrupted)
    assert crc != crc_corrupted, "CRC should differ for corrupted data"
    print("CRC mismatch detection OK")

def test_dry_run_works():
    """Verify dry-run mode works without serial."""
    import subprocess
    r = subprocess.run(
        ['/opt/conda/bin/python', 'tools/autorole_uart_injector.py', '--subject', '108', '--window-index', '0', '--dry-run'],
        capture_output=True, text=True, cwd='/home/appuser/projects/AutoRole'
    )
    assert r.returncode == 0, f"Dry-run failed: {r.stderr}"
    assert 'Dry run' in r.stdout or 'frame would be' in r.stdout, f"Unexpected output: {r.stdout}"
    print("Dry-run works without serial")

if __name__ == "__main__":
    test_uart_frame_packing()
    test_payload_size_for_cnn1d()
    test_crc_mismatch_detection()
    test_dry_run_works()
    print("All host injector tests passed")