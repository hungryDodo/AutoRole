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

def pack_uart_frame(seq, timesteps, channels, payload):
    """Pack a UART frame matching the firmware wire format.

    Format: magic(2) + version(1) + seq(2) + len(2) + payload(N) + crc(4)
    Total for CNN1D [100,27]: 2+1+2+2+2700+4 = 2711 bytes
    """
    # >HBHH: big-endian uint16, uint8, uint16, uint16 = 7 bytes header
    header = struct.pack('>HBHH',
                        UART_MAGIC,    # magic(2)
                        UART_VERSION,  # version(1)
                        seq,           # seq(2)
                        len(payload))  # len(2)

    crc_data = header + payload
    crc = compute_crc32(crc_data)

    frame = header + payload + crc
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

def parse_esp32_response(response_bytes):
    """Parse inference results from ESP32 serial output.

    ESP32 outputs log lines like:
        I (1234) CNN1D_INFER: inference_time_us=38615 arena_kb=62
        I (1235) CNN1D_INFER: label=5 confidence=0.92 margin=0.31

    Args:
        response_bytes: Raw bytes read from serial

    Returns:
        dict with keys: inference_time_us, arena_kb, label, confidence, margin
        or None if parsing fails
    """
    import re
    try:
        text = response_bytes.decode('utf-8', errors='replace')
        result = {}

        # Match inference time and arena
        infer_match = re.search(r'inference_time_us=(\d+)', text)
        arena_match = re.search(r'arena_kb=(\d+)', text)
        if infer_match:
            result['inference_time_us'] = int(infer_match.group(1))
        if arena_match:
            result['arena_kb'] = int(arena_match.group(1))

        # Match classification results
        label_match = re.search(r'label=(\d+)', text)
        conf_match = re.search(r'confidence=([0-9.]+)', text)
        margin_match = re.search(r'margin=([0-9.]+)', text)
        if label_match:
            result['label'] = int(label_match.group(1))
        if conf_match:
            result['confidence'] = float(conf_match.group(1))
        if margin_match:
            result['margin'] = float(margin_match.group(1))

        return result if result else None
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description='Send PAMAP2 windows to ESP32 via UART')
    parser.add_argument('--dataset-config', default='/home/appuser/projects/AutoRole/swarm_sense/experiments/configs/phase4_12_pamap2_subject_disjoint.yaml')
    parser.add_argument('--subject', type=int, required=True, help='Subject ID (101-108)')
    parser.add_argument('--window-index', type=int, default=0, help='Window index to send')
    parser.add_argument('--port', default=None, help='Serial port (e.g., COM8 or /dev/ttyUSB0)')
    parser.add_argument('--baud', type=int, default=921600, help='Baud rate')
    parser.add_argument('--model', default='CNN1D_SMALL_INT8', help='Model name')
    parser.add_argument('--dry-run', action='store_true', help='Write frame to stdout without sending')
    parser.add_argument('--demo-subject', type=int, metavar='N', help='Dry-run with real PAMAP2 data from subject N (no serial needed)')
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
            print(f"  seq={args.window_index}, shape=[{timesteps},{channels}]")
            print(f"  payload_len={len(dummy_payload)}")
        return

    if args.demo_subject is not None:
        # Load real PAMAP2 data and show frame stats without sending
        try:
            window_data = load_pamap2_window(data_root, args.demo_subject, args.window_index)
        except Exception as e:
            print(f"ERROR loading PAMAP2 data: {e}")
            sys.exit(1)

        int8_data = quantize_to_int8(window_data.flatten()[:timesteps * channels])
        payload = int8_data.tobytes()
        frame = pack_uart_frame(
            seq=args.window_index,
            timesteps=timesteps,
            channels=channels,
            payload=payload
        )

        print(f"DEMO subject {args.demo_subject} window {args.window_index}:")
        print(f"  frame_size={len(frame)} bytes (expected 2711)")
        print(f"  magic=0x{UART_MAGIC:04x}, version={UART_VERSION}")
        print(f"  seq={args.window_index}, shape=[{timesteps},{channels}]")
        print(f"  payload_len={len(payload)}")
        print(f"  payload_stats: min={int8_data.min()}, max={int8_data.max()}, mean={int8_data.mean():.2f}")
        print(f"  dry_run: use --port to send for real")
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
    frame = pack_uart_frame(args.window_index, timesteps, channels, payload)

    # Send via serial
    with serial.Serial(args.port, args.baud, timeout=5.0) as ser:
        ser.write(frame)
        print(f"Sent {len(frame)} bytes on {args.port}")
        response = ser.readline()
        print(f"ESP32 response: {response}")

if __name__ == '__main__':
    main()