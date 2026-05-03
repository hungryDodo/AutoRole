#!/usr/bin/env python3
"""Host-side UART injector for sending PAMAP2 windows to ESP32."""
import argparse
import struct
import sys
import os

# Add project to path
sys.path.insert(0, '/home/appuser/projects/AutoRole')

# UART frame constants (must match firmware)
UART_MAGIC = 0x5345  # 'SE'
UART_VERSION = 0x01

def compute_crc32(data):
    """Compute CRC32 of data."""
    import zlib
    return struct.pack('>I', zlib.crc32(data) & 0xFFFFFFFF)

def pack_uart_frame(model_id, seq, timesteps, channels, payload):
    """Pack a UART frame matching the firmware wire format."""
    # Header
    header = struct.pack('>HBB', UART_MAGIC, UART_VERSION, model_id)  # magic(2) + version(1) + model_id(1)
    seq_packed = struct.pack('>I', seq)  # seq uint32
    dims = struct.pack('>HH', timesteps, channels)  # timesteps(2) + channels(2)
    dtype = struct.pack('B', 0)  # 0=int8
    payload_len = struct.pack('>I', len(payload))  # payload_len uint32

    # Combine header parts
    header_full = header + seq_packed + dims + dtype + payload_len

    # CRC over header + payload
    crc_data = header_full + payload
    crc = compute_crc32(crc_data)

    # Full frame
    frame = header_full + payload + crc
    return frame

def quantize_to_int8(data, scale=127.0):
    """Quantize float data to int8 range [-128, 127]."""
    import numpy as np
    # Clip to [-1, 1] range first
    data_clipped = np.clip(data, -1.0, 1.0)
    # Scale to int8 range
    data_scaled = data_clipped * scale
    return data_scaled.astype(np.int8)

def load_pamap2_window(data_root, subject, window_idx):
    """Load a specific PAMAP2 window.

    Args:
        data_root: Root directory containing PAMAP2 dataset
        subject: Subject ID (101-108)
        window_idx: Index of window to retrieve

    Returns:
        window_data: (window_size, 27) float32 ndarray
    """
    from swarm_sense.datasets.parsers.pamap2 import parse_pamap2

    protocol_dir = os.path.join(data_root, 'PAMAP2', 'PAMAP2_Dataset', 'Protocol')
    optional_dir = os.path.join(data_root, 'PAMAP2', 'PAMAP2_Dataset', 'Optional')

    # Try Protocol first, then Optional
    from pathlib import Path
    root = Path(protocol_dir)
    if not root.exists():
        root = Path(optional_dir)

    windowed_data = parse_pamap2(root)

    # Filter by subject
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

def main():
    parser = argparse.ArgumentParser(description='Send PAMAP2 windows to ESP32 via UART')
    parser.add_argument('--dataset-config', default='/home/appuser/projects/AutoRole/swarm_sense/experiments/configs/phase4_12_pamap2_subject_disjoint.yaml')
    parser.add_argument('--subject', type=int, required=True, help='Subject ID (101-108)')
    parser.add_argument('--window-index', type=int, default=0, help='Window index to send')
    parser.add_argument('--port', default=None, help='Serial port (e.g., COM8 or /dev/ttyUSB0)')
    parser.add_argument('--baud', type=int, default=921600, help='Baud rate')
    parser.add_argument('--model', default='CNN1D_SMALL_INT8', help='Model name')
    parser.add_argument('--dry-run', action='store_true', help='Write frame to stdout without sending')
    parser.add_argument('--out-file', default=None, help='Write frame to file instead of stdout')

    args = parser.parse_args()

    # Load PAMAP2 data root
    data_root = os.environ.get('AUTOROLE_DATA_ROOT', '/home/appuser/projects/datasets')

    # CNN1D_SMALL shape: [100, 27]
    timesteps = 100
    channels = 27

    if args.dry_run:
        # Create dummy payload (all zeros representing a typical window)
        dummy_payload = bytes([0] * timesteps * channels)
        frame = pack_uart_frame(
            model_id=1,  # CNN1D_SMALL
            seq=args.window_index,
            timesteps=timesteps,
            channels=channels,
            payload=dummy_payload
        )

        if args.out_file:
            with open(args.out_file, 'wb') as f:
                f.write(frame)
            print(f"Dry run: wrote {len(frame)} bytes to {args.out_file}")
        else:
            print(f"Dry run: frame would be {len(frame)} bytes")
            print(f"  magic=0x{UART_MAGIC:04x}, version={UART_VERSION}")
            print(f"  model_id=1, seq={args.window_index}, shape=[{timesteps},{channels}]")
            print(f"  payload_len={len(dummy_payload)}")
        return

    # Try to import pyserial for real serial
    try:
        import serial
    except ImportError:
        print("ERROR: pyserial not installed. Use --dry-run or install pyserial.")
        print("  pip install pyserial")
        sys.exit(1)

    # Load and quantize PAMAP2 window
    window_data = load_pamap2_window(data_root, args.subject, args.window_index)
    int8_data = quantize_to_int8(window_data.flatten()[:timesteps * channels])
    payload = int8_data.tobytes()

    # Pack frame
    model_id_map = {'CNN1D_SMALL_INT8': 1}
    model_id = model_id_map.get(args.model, 0)
    frame = pack_uart_frame(model_id, args.window_index, timesteps, channels, payload)

    # Send via serial
    with serial.Serial(args.port, args.baud, timeout=5.0) as ser:
        ser.write(frame)
        print(f"Sent {len(frame)} bytes on {args.port}")
        response = ser.readline()
        print(f"ESP32 response: {response}")

if __name__ == '__main__':
    main()