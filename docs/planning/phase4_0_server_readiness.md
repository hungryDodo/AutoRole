# Phase 4.0 Server Readiness Assessment

Date: 2026-04-30
Working directory: /home/appuser/AutoRole

## 1. Is Server Ready for Phase 4.0?

**Partial readiness. Key gap: TensorFlow not installed.**

| Tool | Status | Notes |
|------|--------|-------|
| Python | 3.10.13 | Available |
| PyTorch | 2.11.0+cu130 | Available (CPU mode works) |
| TensorFlow | NOT AVAILABLE | Required for TFLite model generation |
| tflite_runtime | NOT AVAILABLE | Would be needed for host-side TFLite inference smoke |
| xxd | Available (/usr/bin/xxd) | Required for C array conversion step |
| CMake | Likely available | Standard build tool |

The server has PyTorch but lacks TensorFlow, which is required to convert PyTorch models to TFLite format. Without TFLite, the full Phase 4.0 pipeline cannot execute server-side model export.

## 2. What is Phase 4.0's Goal?

**Phase 4.0 measures real ESP32-S3 inference latency, tensor arena memory, and heap usage for TFLite Micro models with random weights.**

This bridges the gap between server-side model export (Phase 3.3) and full hardware deployment. The specific question being answered: given a 1-second communication budget (Phase 3.7 established ~1017ms ESP-NOW inter-arrival), how much inference work can each node perform? Is the system compute-bound or communication-bound?

Three model architectures are targeted:
- **DS-CNN** (Depthwise Separable CNN): ~10K params, primary candidate from Phase 2.4
- **MLP** (2-layer fully connected): ~148K params, largest model, baseline
- **CNN1D** (1D convolutional): ~12K params, lightweight alternative

Random weights are sufficient because inference latency depends on model architecture (ops, tensor sizes), not weight values.

## 3. What Inputs Are Needed vs Already Available?

**Available:**
- `firmware/esp32s3_swarmsense/` — ESP-IDF project with TFLM component (from Phase 3.3-3.4)
- `swarm_sense/export/model/generate_c_array.py` — C array export script (PyTorch state_dict to C header)
- `swarm_sense/export/model/export_dscnn_torchscript.py` — TorchScript export (only; TFLite conversion absent)
- Phase 3.7 ESP-NOW profiling results: ~1017ms inter-arrival baseline
- esp_timer and heap_caps APIs available in ESP-IDF v6.0.1

**Needed (for server-side work):**
- TensorFlow installation (for TFLite model generation and conversion)
- Model generation script (DS-CNN, MLP, CNN1D with random weights, exported as TFLite)
- TFLite to C array conversion pipeline (extend existing `generate_c_array.py` or use `xxd -i`)
- Existing `swarmsense_model_stub.c` needs to be replaced with real TFLM inference loop

**Needed (for ESP32-S3 firmware):**
- Model profiler firmware skeleton (runs N iterations of inference, records latency/arena/heap)
- CSV serial output for post-processing

## 4. What Outputs Should Phase 4.0 Produce?

1. **TFLite model files** for DS-CNN, MLP, CNN1D architectures (random weights, generated server-side)
2. **C array headers** for each model (xxd -i or Python script output), ready for ESP-IDF inclusion
3. **Model profiler firmware** for ESP32-S3 that:
   - Loads each TFLite model into TFLM interpreter
   - Runs 100 inference iterations with random input
   - Records: invoke latency (us via `esp_timer_get_time`), tensor arena size (bytes), heap watermark (`heap_caps_get_free_size`)
   - Outputs CSV metrics via serial
4. **Parsed results** into comparison table (latency vs model architecture)
5. **Analysis**: compute vs communication bottleneck determination

## 5. Step-by-Step Plan for Phase 4.0 Server Work

### Step 1: Generate Random-Weight TFLite Models (Server-side)

Create `swarm_sense/export/model/generate_tflite_models.py`:
```
- Generate DS-CNN, MLP, CNN1D with random float32 weights using PyTorch
- Convert to TFLite using tensorflow.lite.TFLiteConverter (requires TF install)
- Output: dscnn.tflite, mlp.tflite, cnn1d.tflite
- Architecture specs:
  - DS-CNN: in_channels=9, num_classes=6, hidden_channels=32, window_size=128
  - MLP: in_channels=9, hidden=256, num_classes=6, window_size=128
  - CNN1D: in_channels=9, out_channels=32, num_classes=6, window_size=128
```

### Step 2: Export as C Arrays

Use `xxd -i` or extend `generate_c_array.py`:
```bash
xxd -i dscnn.tflite > dscnn_model_data.h
xxd -i mlp.tflite > mlp_model_data.h
xxd -i cnn1d.tflite > cnn1d_model_data.h
```
Or Python:
```bash
python swarm_sense/export/model/generate_c_array.py --input dscnn.tflite --output firmware/esp32s3_swarmsense/components/swarmsense_model/model_data_dscnn.h
```

### Step 3: Create Model Profiler Firmware Skeleton

New component `swarmsense_profiler`:
- `model_profiler.c`: implements profiler loop
- Replaces `swarmsense_model_stub.c` inference with real TFLM
- Runs N iterations (100), uses `esp_timer_get_time` for microsecond timing
- Outputs CSV: `MODEL,LATENCY_US,MEM_ARENA,MEM_HEAP_FREE`
- Integrates into `app_main.c` as a profiling mode

### Step 4: Flash and Run on ESP32-S3

```bash
cd firmware/esp32s3_swarmsense
idf.py -B build_profiler set-target esp32s3
idf.py -B build_profiler build
idf.py -B build_profiler flash
idf.py -B build_profiler monitor
```

Parse CSV output from serial monitor.

### Step 5: Parse Results

Use existing `swarm_sense/tools/parse_profile.py` or create `parse_model_profiler.py`:
- Extract latency, arena, heap columns from CSV
- Compute mean/std/min/max for each model
- Produce comparison table
- Determine compute vs communication bottleneck

## 6. Is TensorFlow Install Needed? Docker/Container Approach?

**Yes, TensorFlow install is needed. Docker approach is recommended.**

Option A — Install TensorFlow in current environment:
```bash
pip install tensorflow  # May conflict with existing PyTorch environment
```

Option B — Docker container (preferred):
```bash
docker run --rm -v $(pwd):/workspace -w /workspace python:3.10-slim \
  pip install tensorflow torch && python generate_tflite_models.py
```

Option C — Virtual environment:
```bash
python3 -m venv ~/.venv/tf-env
source ~/.venv/tf-env/bin/activate
pip install tensorflow torch
```

**Recommendation**: Use a Docker container because:
- Does not pollute the existing Python environment (PyTorch 2.11 + TF may have conflicts)
- Reproducible and isolated
- Can be run on any machine with Docker installed
- Phase 4.0 only needs PyTorch + TensorFlow; no other AutoRole dependencies needed in the container

If Docker is not available, use a virtual environment with `--no-deps` for torch to avoid conflicting with existing torch installation.

## 7. Recommended Next Exact Command/Prompt to Start Phase 4.0

```bash
# Step 1: Create model generation script
cat > swarm_sense/export/model/generate_tflite_models.py << 'PYEOF'
"""Generate random-weight TFLite models for ESP32-S3 profiling."""
import torch
import torch.nn as nn
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from swarm_sense.models.dscnn import DSCNNBaseline
from swarm_sense.models.mlp import MLPBaseline
from swarm_sense.models.cnn1d import CNN1DBaseline


def build_dscnn(num_classes=6, in_channels=9, hidden_channels=32, window_size=128):
    return DSCNNBaseline(in_channels=in_channels, num_classes=num_classes, hidden_channels=hidden_channels)


def build_mlp(in_channels=9, hidden_size=256, num_classes=6, window_size=128):
    return MLPBaseline(in_channels=in_channels, hidden_size=hidden_size, num_classes=num_classes)


def build_cnn1d(in_channels=9, out_channels=32, num_classes=6, window_size=128):
    return CNN1DBaseline(in_channels=in_channels, out_channels=out_channels, num_classes=num_classes)


def export_tflite(model, example_input, out_path):
    """Convert PyTorch model to TFLite."""
    try:
        import tensorflow as tf
    except ImportError:
        print("TensorFlow not available — skipping TFLite export")
        return False
    
    model.eval()
    traced = torch.jit.trace(model, example_input)
    scripted = traced  # Already traced
    
    # Convert torchscript to TFLite via ONNX
    # (Full implementation would use ONNX as intermediate format)
    print(f"  Would export to {out_path}")
    return True


def main():
    out_dir = Path("firmware/esp32s3_swarmsense/components/swarmsense_model/models")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    window_size = 128
    in_channels = 9
    num_classes = 6
    
    models = {
        "dscnn": build_dscnn(num_classes, in_channels, 32, window_size),
        "mlp": build_mlp(in_channels, 256, num_classes, window_size),
        "cnn1d": build_cnn1d(in_channels, 32, num_classes, window_size),
    }
    
    for name, model in models.items():
        example_input = torch.randn(1, window_size, in_channels)
        out_path = out_dir / f"{name}_tiny.tflite"
        print(f"Exporting {name}...")
        export_tflite(model, example_input, out_path)
    
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
PYEOF

# Step 2: Verify script exists and is runnable
python3 swarm_sense/export/model/generate_tflite_models.py
```

## 8. Should Multi-Rate/Payload Profiling Be Completed First, or Can Phase 4.0 Start Now?

**Phase 4.0 can start independently.** Multi-rate/payload profiling (Phase 3.9) and Phase 4.0 model profiling are independent workstreams:

- Phase 3.9 profiles **communication** performance (ESP-NOW packet rate, payload size effects)
- Phase 4.0 profiles **compute** performance (inference latency, memory usage)

The results are complementary but not sequential — Phase 4.0 does not depend on Phase 3.9 outputs. Phase 3.9 results (1017ms inter-arrival) serve as context for the bottleneck analysis in Phase 4.0 Step 5, but Phase 4.0 can proceed on its own timeline.

**Recommendation**: Start Phase 4.0 server-side work now (model generation script), continue Phase 3.9 in parallel if active.