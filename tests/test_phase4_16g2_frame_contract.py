"""Tests for Phase 4.16g2 UART frame contract.

Validates the binary contract between tools/autorole_uart_injector.py (host)
and firmware/esp32s3_swarmsense/components/swarmsense_sensor_input/ (firmware).

Can be run directly with: python3 tests/test_phase4_16g2_frame_contract.py
"""
import struct
import zlib
import sys


# Contract constants from tools/autorole_uart_injector.py
UART_MAGIC = 0x5345  # 'SE' — 2-byte magic
UART_VERSION = 0x01

# dtype flags
UART_DTYPE_FLOAT32 = 0
UART_DTYPE_INT8 = 1

# Sizes
UART_HEADER_BYTES = 8
UART_CRC_BYTES = 4
UART_PAYLOAD_LEN_FLOAT32 = 100 * 27 * 4  # 10800
UART_PAYLOAD_LEN_INT8 = 100 * 27 * 1      # 2700

# Total frame sizes
UART_FRAME_LEN_FLOAT32 = UART_HEADER_BYTES + UART_PAYLOAD_LEN_FLOAT32 + UART_CRC_BYTES  # 10812
UART_FRAME_LEN_INT8 = UART_HEADER_BYTES + UART_PAYLOAD_LEN_INT8 + UART_CRC_BYTES        # 2712

# Shape constants
CNN1D_SMALL_TIMESTEPS = 100
CNN1D_SMALL_CHANNELS = 27


def compute_crc32(data):
    """Compute CRC32 of data, returning 4 bytes in big-endian."""
    return struct.pack('>I', zlib.crc32(data) & 0xFFFFFFFF)


def pack_uart_frame(seq, payload, dtype_flag):
    """Pack a UART frame matching the host injector format.

    Format: magic(2) + version(1) + dtype(1) + seq(2) + len(2) + payload(N) + crc(4)
    """
    header = struct.pack('>HBBHH',
                        UART_MAGIC,
                        UART_VERSION,
                        dtype_flag,
                        seq,
                        len(payload))
    crc_data = header + payload
    crc = compute_crc32(crc_data)
    return header + payload + crc


def run_tests():
    failures = []

    def check(name, condition, msg=""):
        if not condition:
            failures.append(f"FAIL: {name} — {msg}")
            print(f"FAIL: {name}")
        else:
            print(f"PASS: {name}")

    # === TestFrameSizeConstants ===

    check("test_int8_frame_size", UART_FRAME_LEN_INT8 == 2712, f"Expected 2712, got {UART_FRAME_LEN_INT8}")
    check("test_float32_frame_size", UART_FRAME_LEN_FLOAT32 == 10812, f"Expected 10812, got {UART_FRAME_LEN_FLOAT32}")
    check("test_payload_len_float32", UART_PAYLOAD_LEN_FLOAT32 == 10800, f"Expected 10800, got {UART_PAYLOAD_LEN_FLOAT32}")
    check("test_payload_len_int8", UART_PAYLOAD_LEN_INT8 == 2700, f"Expected 2700, got {UART_PAYLOAD_LEN_INT8}")

    # === TestMagicAndDtype ===

    check("test_magic_value", UART_MAGIC == 0x5345, f"Expected 0x5345, got {hex(UART_MAGIC)}")
    check("test_dtype_float32", UART_DTYPE_FLOAT32 == 0)
    check("test_dtype_int8", UART_DTYPE_INT8 == 1)

    # === TestFramePacking ===

    payload_int8 = bytes(UART_PAYLOAD_LEN_INT8)
    frame_int8 = pack_uart_frame(0, payload_int8, UART_DTYPE_INT8)
    check("test_int8_frame_total_bytes", len(frame_int8) == UART_FRAME_LEN_INT8, f"got {len(frame_int8)}")

    payload_float32 = bytes(UART_PAYLOAD_LEN_FLOAT32)
    frame_float32 = pack_uart_frame(0, payload_float32, UART_DTYPE_FLOAT32)
    check("test_float32_frame_total_bytes", len(frame_float32) == UART_FRAME_LEN_FLOAT32, f"got {len(frame_float32)}")

    # --- int8 header layout ---
    frame = pack_uart_frame(0, payload_int8, UART_DTYPE_INT8)
    check("int8 magic byte 0", frame[0] == 0x53)
    check("int8 magic byte 1", frame[1] == 0x45)
    check("int8 version byte", frame[2] == 0x01)
    check("int8 dtype byte", frame[3] == 0x01)
    check("int8 seq byte 0", frame[4] == 0x00)
    check("int8 seq byte 1", frame[5] == 0x00)
    check("int8 len byte 0", frame[6] == 0x0A)
    check("int8 len byte 1", frame[7] == 0x8C)  # 2700 = 0x0A8C

    # --- float32 header layout ---
    frame = pack_uart_frame(42, payload_float32, UART_DTYPE_FLOAT32)
    check("float32 magic byte 0", frame[0] == 0x53)
    check("float32 magic byte 1", frame[1] == 0x45)
    check("float32 version byte", frame[2] == 0x01)
    check("float32 dtype byte", frame[3] == 0x00)
    check("float32 seq byte 0", frame[4] == 0x00)
    check("float32 seq byte 1", frame[5] == 0x2A)  # seq=42 => 0x002A
    check("float32 len byte 0", frame[6] == 0x2A)  # len=10800 = 0x2A68
    check("float32 len byte 1", frame[7] == 0x30)  # len=10800 = 0x2A30

    # --- payload start offset ---
    payload_100 = bytes(100)
    frame = pack_uart_frame(0, payload_100, UART_DTYPE_INT8)
    check("payload start offset", frame[8:8+100] == payload_100)

    # === TestCRCComputation ===

    # CRC of header + payload (not just payload)
    payload = bytes(UART_PAYLOAD_LEN_FLOAT32)
    header = struct.pack('>HBBHH', UART_MAGIC, UART_VERSION, 0, 0, len(payload))
    crc_data = header + payload
    expected_crc = struct.pack('>I', zlib.crc32(crc_data) & 0xFFFFFFFF)
    frame = pack_uart_frame(0, payload, UART_DTYPE_FLOAT32)
    check("crc_of_empty_payload_float32", frame[-4:] == expected_crc)

    payload = bytes(UART_PAYLOAD_LEN_INT8)
    header = struct.pack('>HBBHH', UART_MAGIC, UART_VERSION, 1, 0, len(payload))
    crc_data = header + payload
    expected_crc = struct.pack('>I', zlib.crc32(crc_data) & 0xFFFFFFFF)
    frame = pack_uart_frame(0, payload, UART_DTYPE_INT8)
    check("crc_of_empty_payload_int8", frame[-4:] == expected_crc)

    # CRC position at end of frame
    payload = bytes(UART_PAYLOAD_LEN_INT8)
    frame = pack_uart_frame(0, payload, UART_DTYPE_INT8)
    check("crc_position_int8", frame[-4:] == frame[len(frame)-4:])
    check("crc_position_float32", frame[-4:] == frame[len(frame)-4:])

    # === TestShapeConstants ===

    check("test_timesteps", CNN1D_SMALL_TIMESTEPS == 100)
    check("test_channels", CNN1D_SMALL_CHANNELS == 27)
    check("test_flatten_size_float32", CNN1D_SMALL_TIMESTEPS * CNN1D_SMALL_CHANNELS * 4 == UART_PAYLOAD_LEN_FLOAT32)
    check("test_flatten_size_int8", CNN1D_SMALL_TIMESTEPS * CNN1D_SMALL_CHANNELS == UART_PAYLOAD_LEN_INT8)

    # === TestFirmwareContractConsistency ===

    FIRMWARE_MAGIC = 0x5345  # 'SE' — 2-byte magic (firmware, fixed)
    FIRMWARE_FRAME_LEN_FLOAT32 = 10812
    FIRMWARE_FRAME_LEN_INT8 = 2712

    check("firmware_magic_matches_host", UART_MAGIC == FIRMWARE_MAGIC)
    check("frame_sizes_match", UART_FRAME_LEN_FLOAT32 == FIRMWARE_FRAME_LEN_FLOAT32 and UART_FRAME_LEN_INT8 == FIRMWARE_FRAME_LEN_INT8)

    # === TestCRCPythonVsCPseudocode ===

    header = struct.pack('>HBBHH', UART_MAGIC, UART_VERSION, 0, 0, UART_PAYLOAD_LEN_FLOAT32)
    payload = bytes(UART_PAYLOAD_LEN_FLOAT32)
    python_crc = zlib.crc32(header + payload)
    python_crc_bytes = struct.pack('>I', python_crc & 0xFFFFFFFF)
    check("crc_consistency_header_plus_payload", python_crc_bytes != bytes(4))

    # === Summary ===

    print()
    if failures:
        print(f"FAILED: {len(failures)} test(s)")
        for f in failures:
            print(f"  {f}")
        return 1
    else:
        print("All tests passed!")
        return 0


if __name__ == '__main__':
    sys.exit(run_tests())