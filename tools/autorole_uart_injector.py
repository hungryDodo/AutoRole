#!/usr/bin/env python3
"""Host-side UART injector for sending PAMAP2 windows to ESP32.

Supports float32 and int8 payload types.
"""
import argparse
import struct
import sys
import os
import time

# UART frame constants (must match firmware)
UART_MAGIC = 0x5345  # 'SE'
UART_VERSION = 0x01


def compute_crc32(data):
    """Compute CRC32 of data."""
    import zlib
    return struct.pack('>I', zlib.crc32(data) & 0xFFFFFFFF)


def pack_uart_frame(seq, timesteps, channels, payload, dtype_flag=0):
    """Pack a UART frame matching the firmware wire format.

    Format: magic(2) + version(1) + dtype(1) + seq(2) + len(2) + payload(N) + crc(4)

    dtype_flag: 0=float32, 1=int8
    Float32 CNN1D [100,27]: 2+1+1+2+2+10800+4 = 10812 bytes
    Int8   CNN1D [100,27]: 2+1+1+2+2+2700+4  = 2712 bytes
    """
    header = struct.pack('>HBBHH',
                        UART_MAGIC,    # magic(2)
                        UART_VERSION,  # version(1)
                        dtype_flag,    # dtype(1): 0=float32, 1=int8
                        seq,           # seq(2)
                        len(payload))  # len(2)

    crc_data = header + payload
    crc = compute_crc32(crc_data)

    frame = header + payload + crc
    return frame


def make_payload_float32(data, timesteps, channels):
    """Create float32 payload from float array."""
    import numpy as np
    flat = np.asarray(data, dtype=np.float32).flatten()[:timesteps * channels]
    return flat.tobytes()


def make_payload_int8(data, timesteps, channels, scale=127.0):
    """Quantize float data to int8 range [-128, 127]."""
    import numpy as np
    flat = np.asarray(data, dtype=np.float32).flatten()[:timesteps * channels]
    data_clipped = np.clip(flat, -1.0, 1.0)
    data_scaled = data_clipped * scale
    return data_scaled.astype(np.int8).tobytes()


def load_pamap2_window(data_root, subject, window_idx):
    """Load a specific PAMAP2 window."""
    from swarm_sense.datasets.parsers.pamap2 import parse_pamap2
    from pathlib import Path

    protocol_dir = os.path.join(data_root, 'PAMAP2', 'PAMAP2_Dataset', 'Protocol')
    optional_dir = os.path.join(data_root, 'PAMAP2', 'PAMAP2_Dataset', 'Optional')

    root = Path(protocol_dir)
    if not root.exists():
        root = Path(optional_dir)

    windowed_data = parse_pamap2(root)
    subject_mask = windowed_data['subject_id'] == subject
    subject_windows = {k: v[subject_mask] for k, v in windowed_data.items()}

    if len(subject_windows['X']) == 0:
        raise ValueError(f"No windows found for subject {subject}")
    if window_idx >= len(subject_windows['X']):
        raise ValueError(
            f"Window index {window_idx} out of range for subject {subject} "
            f"(only {len(subject_windows['X'])} windows)"
        )
    return subject_windows['X'][window_idx]


def parse_esp32_response(response_bytes):
    """Parse inference results from ESP32 serial output."""
    import re
    try:
        text = response_bytes.decode('utf-8', errors='replace')
        result = {}
        for key, pattern in [
            ('invoke_us', r'invoke_us=(\d+)'),
            ('arena_kb', r'arena_kb=(\d+)'),
            ('label', r'label=(\d+)'),
            ('confidence', r'confidence=([0-9.]+)'),
            ('margin', r'margin=([0-9.]+)'),
            ('arena_bytes', r'arena_bytes=(\d+)'),
        ]:
            m = re.search(pattern, text)
            if m:
                val = m.group(1)
                result[key] = float(val) if '.' in val else int(val)
        return result if result else None
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description='Send PAMAP2 windows to ESP32 via UART')
    parser.add_argument('--subject', type=int, required=True, help='Subject ID (101-108)')
    parser.add_argument('--window-index', type=int, default=0, help='Window index to send')
    parser.add_argument('--port', '--serial-port', dest='port', default=None,
                        help='Serial port (e.g., COM8 or /dev/ttyUSB0)')
    parser.add_argument('--baud', type=int, default=921600, help='Baud rate')
    parser.add_argument('--model', default='CNN1D_SMALL_PAMAP2', help='Model name')
    parser.add_argument('--payload-dtype', default='float32', choices=['float32', 'int8'],
                        help='Payload data type (float32=10800 bytes, int8=2700 bytes)')
    parser.add_argument('--dry-run', action='store_true', help='Show frame without sending')
    parser.add_argument('--out-file', default=None, help='Write frame to file')
    parser.add_argument('--readback/--no-readback', default=True,
                        help='Read ESP32 response after sending (default: on)')
    parser.add_argument('--timeout-ms', type=int, default=5000,
                        help='Readback timeout in ms (default: 5000)')
    parser.add_argument('--repeat', type=int, default=1,
                        help='Number of times to repeat send (default: 1)')

    args = parser.parse_args()

    timesteps = 100
    channels = 27

    # Determine dtype flag
    dtype_flag = 1 if args.payload_dtype == 'int8' else 0
    dtype_name = args.payload_dtype

    if args.dry_run:
        if dtype_flag == 0:
            # 10800 bytes of zeros (100*27*4) — dummy float32
            payload = bytes(timesteps * channels * 4)
        else:
            payload = bytes([0] * timesteps * channels)

        frame = pack_uart_frame(args.window_index, timesteps, channels, payload, dtype_flag)

        if args.out_file:
            with open(args.out_file, 'wb') as f:
                f.write(frame)
            print(f"Dry run: wrote {len(frame)} bytes to {args.out_file}")
        else:
            print(f"Dry run: frame would be {len(frame)} bytes")
            print(f"  model={args.model}, dtype={dtype_name}")
            print(f"  magic=0x{UART_MAGIC:04x}, version={UART_VERSION}, dtype_flag={dtype_flag}")
            print(f"  seq={args.window_index}, shape=[{timesteps},{channels}]")
            print(f"  payload_len={len(payload)}")
            print(f"  frame_header_bytes=8, crc_bytes=4")
        return

    # Real serial path
    try:
        import serial
    except ImportError:
        print("ERROR: pyserial not installed. Use --dry-run or: pip install pyserial")
        sys.exit(1)

    data_root = os.environ.get('AUTOROLE_DATA_ROOT', '')
    if not data_root:
        print("ERROR: set AUTOROLE_DATA_ROOT environment variable to PAMAP2 dataset root")
        sys.exit(1)

    window_data = load_pamap2_window(data_root, args.subject, args.window_index)

    if dtype_flag == 0:
        payload = make_payload_float32(window_data, timesteps, channels)
    else:
        payload = make_payload_int8(window_data, timesteps, channels)

    frame = pack_uart_frame(args.window_index, timesteps, channels, payload, dtype_flag)

    timeout_s = args.timeout_ms / 1000.0

    for rep in range(args.repeat):
        if args.repeat > 1:
            print(f"[{rep+1}/{args.repeat}] ", end="")

        with serial.Serial(args.port, args.baud, timeout=timeout_s) as ser:
            ser.write(frame)
            print(f"Sent {len(frame)} bytes on {args.port} at {args.baud} baud")
            print(f"  model={args.model}, dtype={dtype_name}")

            if args.readback:
                deadline = time.time() + timeout_s
                lines = []
                while time.time() < deadline:
                    line = ser.readline()
                    if line:
                        decoded = line.decode('utf-8', errors='replace').strip()
                        if decoded:
                            lines.append(decoded)
                            if any(kw in decoded for kw in ['UART_CRC_OK', 'UART_INVOKE_DONE',
                                    'UART_INVOKE_FAILED', 'invoke_us', 'UART_FRAME_RX']):
                                print(f"  ESP: {decoded[:120]}")
                    else:
                        break

                if not lines:
                    print("  WARNING: no response from ESP32 (timeout)")
                else:
                    # Try to parse invoke_us from all lines
                    for line in lines:
                        if 'invoke_us=' in line:
                            parsed = parse_esp32_response(line.encode())
                            if parsed:
                                print(f"  parsed: {parsed}")
                                break
            print()


if __name__ == '__main__':
    main()
