# ESP-DL Model Conversion Plan

**For when/if ESP-DL becomes the primary runtime**

## Prerequisites

```bash
# Environment setup
conda create -n esp-dl python=3.8 -y
conda activate esp-dl

# Install Espressif toolchain
pip install esp-ppq apache-tvm
pip install torch onnx tf2onnx

# Verify
python -c "import esp_ppq; print('ESP-PPQ installed')"
```

## Step 1: Model Preprocessing — BatchNorm Folding

DS-CNN uses `BatchNorm1d` which ESP-DL does not support. Must fold into Conv weights before export.

```python
# fold_batchnorm.py
import torch
import torch.nn as nn

def fold_conv_bn(model: nn.Module) -> nn.Module:
    """
    Fold BatchNorm into preceding Conv1d weights.
    After folding, BatchNorm layers are removed from the graph.
    """
    children = list(model.named_children())
    new_children = []

    for i in range(len(children)):
        name, module = children[i]

        if isinstance(module, nn.BatchNorm1d):
            # Find preceding Conv1d
            prev_name, prev_module = children[i - 1]
            if isinstance(prev_module, nn.Conv1d):
                # Fuse Conv + BN into Conv (in-place)
                folded = torch.nn.utils.fuse.fuse_conv_bn_eval(
                    prev_module, module
                )
                # Replace the conv in new_children
                new_children[-1] = (prev_name, folded)
                continue  # Skip BN

        new_children.append((name, module))

    return nn.Sequential(
        OrderedDict(new_children)
    )
```

## Step 2: Export to ONNX (optional intermediate step)

```python
# Step 2a: CNN1D (no BatchNorm needed)
import torch
from swarm_sense.models.cnn1d import build_cnn1d

model = build_cnn1d(in_channels=9, num_classes=13)
model.eval()

# Trace with example input
dummy_input = torch.randn(1, 128, 9)  # (batch=1, window, channels)
torch.jit.trace(model, dummy_input)
torch.onnx.export(model, dummy_input, "cnn1d.onnx", input_names=["input"], output_names=["output"])
```

```python
# Step 2b: DS-CNN (after BatchNorm folding)
import torch
from swarm_sense.models.dscnn import build_dscnn

model = build_dscnn(in_channels=9, num_classes=13)
model = fold_conv_bn(model)  # Preprocess to remove BatchNorm
model.eval()

dummy_input = torch.randn(1, 500, 9)  # MHEALTH window size
torch.onnx.export(model, dummy_input, "dscnn.onnx", input_names=["input"], output_names=["output"])
```

## Step 3: Quantize with ESP-PPQ

```python
import numpy as np
from esp_ppq import espdl_quantize_torch, QuantFormat, QuantScheme

# For CNN1D (directly from PyTorch):
model = build_cnn1d(in_channels=9, num_classes=13)
model.eval()

# Representative calibration dataset (100-500 samples)
# Using synthetic data for structural validation
calib_data = [torch.randn(1, 128, 9) for _ in range(100)]

quantized = espdl_quantize_torch(
    model=model,
    input_shape=[1, 128, 9],
    input_dtype='float32',
    quant_format=QuantFormat.QDQ,
    quant_scheme=QuantScheme.WSym,
    export_test_values=True,
    inputs=calib_data,
)

# Output: cnn1d.espdl, cnn1d.info, cnn1d.json
```

```python
# For DS-CNN (after BatchNorm folding):
from fold_batchnorm import fold_conv_bn

model = build_dscnn(in_channels=9, num_classes=13)
model = fold_conv_bn(model)  # Remove BatchNorm first
model.eval()

calib_data = [torch.randn(1, 500, 9) for _ in range(100)]

quantized = espdl_quantize_torch(
    model=model,
    input_shape=[1, 500, 9],
    input_dtype='float32',
    quant_format=QuantFormat.QDQ,
    quant_scheme=QuantScheme.WSym,
    export_test_values=True,
    inputs=calib_data,
)

# Output: dscnn.espdl, dscnn.info, dscnn.json
```

## Step 4: Verify Quantized Model Accuracy

```python
# Load and run quantized model for accuracy check
import esp_ppq

# Build TorchExecutor with quantized graph
from esp_ppq import TorchExecutor

quantized_base = quantized  # from step above
executor = TorchExecutor(quantized_base)

# Test with held-out data
test_data = load_test_samples()  # real sensor data
accuracy = executor.evaluate(test_data)

print(f"Quantized accuracy: {accuracy}")
print(f"Reference (float) accuracy: {reference_accuracy}")

# If accuracy drop > 2%, consider:
# - More calibration samples
# - Per-channel quantization (if ESP32-P4 target)
# - Mixed precision (float32 for sensitive layers)
```

## Step 5: Build Firmware

```bash
# In firmware directory
idf.py add-dependency esp-dl

# Create partition for model in partitions.csv:
# Name:   espdl, Type: data, SubType: spiffs, Size: 256K

# Copy model to spiffs
python components/spiffsgen.py build/dscnn.espdl /spiffs/dscnn.espdl
```

```c
// In app_main.c
#include "esp_dl.h"

static const dl_tensor_shape_t input_shape = {1, {1, 500, 9}};
static const dl_tensor_shape_t output_shape = {1, {1, 13}};

void app_main(void) {
    ESP_ERROR_CHECK(esp_dl_init());

    // Load model from SPIFFS
    esp_dl_model_t* model = esp_dl_load_model("/spiffs/dscnn.espdl");

    // Allocate tensors
    esp_dl_tensor_t* input = esp_dl_alloc_tensor(&input_shape, ESP_DL_INT8);
    esp_dl_tensor_t* output = esp_dl_alloc_tensor(&output_shape, ESP_DL_INT8);

    while (1) {
        // Fill input from sensor
        read_sensor_window(input->data.int8);

        // Run inference
        esp_dl_run_model(model, input, output);

        // Post-process
        int prediction = argmax_int8(output->data.int8, 13);

        vTaskDelay(pdMS_TO_TICKS(100));
    }
}
```

## Step 6: Profile on Device

```bash
# Build with profiling enabled
idf.py build
idf.py flash monitor

# In serial output, look for:
# - Inference latency (ms)
# - Peak memory usage
# - Per-operator timing breakdown
```

## Model-Specific Configs

Place per-model config files in `config_examples/`:

- `cnn1d_128_9.yaml` — for CNN1D with 128-window, 9-channel input
- `dscnn_500_9.yaml` — for DS-CNN with MHEALTH 500-window, 9-channel input
- `dscnn_tiny_512_9.yaml` — for tiny DS-CNN with 512-window synthetic data

## Troubleshooting

| Error | Cause | Solution |
|-------|-------|----------|
| `No module named 'esp_ppq'` | Not installed | `pip install esp-ppq` |
| `BatchNorm not supported` | DS-CNN has BN layer | Run fold_batchnorm.py first |
| `batch_size != 1` | Model has dynamic batch | Set batch=1 in trace input |
| `16-byte alignment error` | Calibration data issue | Ensure inputs are 16-byte aligned |
| `INT8 only for activations` | Non-INT8 op used | Verify all ops are quantizable |