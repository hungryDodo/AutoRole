# Model Export Module
# Phase 4.0 — TinyML Model Export for ESP32-S3 Profiling

This module exports random-weight neural network models to TFLite flatbuffer format
for ESP32-S3 latency, arena, and heap profiling via TensorFlow Lite Micro.

## Models

- **DS-CNN**: Depthwise Separable CNN — smallest, ESP32-S3 friendly
- **MLP**: 2-layer Dense network — largest model, baseline
- **CNN1D**: 1D Convolution network — lightweight alternative

## Structure

```
model/
├── __init__.py
├── model_defs.py       # Keras model builders
├── export_tflite.py    # CLI export tool
├── estimate_model_memory.py  # Memory estimation
├── configs/           # YAML configs per model
└── host_smoke/        # Host-side smoke test
```

## Usage

Export a model:
```bash
python export_tflite.py --config configs/dscnn_random.yaml --out artifacts/
```

Estimate memory:
```bash
python estimate_model_memory.py --model dscnn --input-shape 128 9 --num-classes 8
```

Run smoke test:
```bash
python host_smoke/run_tflite_smoke.py artifacts/phase4_0/models/dscnn_random.tflite
```

## C Array Generation (Phase 4.0)

Converts TFLite flatbuffer models to C byte arrays for ESP-IDF flash storage.

### Workflow

1. Place `.tflite` files in `artifacts/phase4_0/models/`
2. Run conversion:
```bash
python swarm_sense/export/model/generate_c_array.py \
    --model artifacts/phase4_0/models/<model_name>.tflite \
    --out artifacts/phase4_0/c_arrays/<model_name>/ \
    --name <model_name>
```

### Output Files

- `model_data.h` - Header with extern declarations
- `model_data.cc` - C++ source with byte array and length
- `metadata.json` - Artifact tracking (symbol, size, sha256)

### Metadata Fields

| Field | Description |
|-------|-------------|
| `model_name` | Name of the model |
| `array_symbol` | C symbol for the array (`g_model_data`) |
| `size_bytes` | File size in bytes |
| `sha256` | SHA256 hash for integrity verification |
| `output_dir` | Path to output files |
| `status` | `success` or `error` |

### C Array Usage in ESP-IDF

```cpp
#include "model_data.h"

// Access model data
extern const unsigned char g_model_data[];
extern const int g_model_data_len;

// Use with TFLite interpreter
tflite::AllOpsResolver resolver;
tflite::FlatBufferModel model(g_model_data);
```

## Constraints

- All models ≤ 150K parameters (ESP32-S3 memory limit)
- Input shape: (128, 9) — 128 timestep windows, 9 sensor channels
- 8 output classes
- Float32 only (no quantization for first-pass profiling)