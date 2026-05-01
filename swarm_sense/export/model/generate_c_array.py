#!/usr/bin/env python3
"""Convert TFLite flatbuffer to C byte array for ESP-IDF inclusion."""
import argparse
import hashlib
import json
import os
import struct


def tensor_to_c_array(tflite_path, output_dir, model_name):
    """Read .tflite binary, output .cc and .h files."""
    with open(tflite_path, 'rb') as f:
        data = f.read()

    size = len(data)
    sha256 = hashlib.sha256(data).hexdigest()

    # Generate .h file
    h_content = f"""// Auto-generated. Do not edit.
// Model: {model_name}
#ifndef MODEL_DATA_{model_name.upper()}_H
#define MODEL_DATA_{model_name.upper()}_H

#include <cstdint>

extern const unsigned char g_model_data[];
extern const int g_model_data_len;

#endif // MODEL_DATA_{model_name.upper()}_H
"""

    # Generate .cc file
    # 16 bytes per line for readability and valid C++ syntax
    lines = []
    for i in range(0, len(data), 16):
        chunk = data[i:i+16]
        hex_str = ', '.join(f'0x{b:02x}' for b in chunk)
        lines.append(f'    {hex_str},')
    cc_content = f"""// Auto-generated. Do not edit.
// Model: {model_name}
// Size: {size} bytes
// SHA256: {sha256}
#include "model_data.h"

const unsigned char g_model_data[] = {{
{chr(10).join(lines)}
}};
const int g_model_data_len = {size};
"""

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'model_data.h'), 'w') as f:
        f.write(h_content)
    with open(os.path.join(output_dir, 'model_data.cc'), 'w') as f:
        f.write(cc_content)

    # Metadata JSON
    meta = {
        'model_name': model_name,
        'array_symbol': 'g_model_data',
        'size_bytes': size,
        'sha256': sha256,
        'output_dir': output_dir,
        'status': 'success'
    }
    meta_path = os.path.join(output_dir, 'metadata.json')
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"Generated C array: {size} bytes, SHA256: {sha256[:16]}...")
    print(f"Files: {os.path.join(output_dir, 'model_data.h')}, {os.path.join(output_dir, 'model_data.cc')}")
    return meta


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Convert TFLite to C array')
    parser.add_argument('--model', required=True, help='Path to .tflite file')
    parser.add_argument('--out', required=True, help='Output directory')
    parser.add_argument('--name', default='model', help='Model name')
    args = parser.parse_args()
    result = tensor_to_c_array(args.model, args.out, args.name)
    print(f"Status: {result['status']}")