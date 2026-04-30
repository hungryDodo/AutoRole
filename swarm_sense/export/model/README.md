# DS-CNN Model Export

## Status
- TFLite conversion: SKIPPED (TensorFlow not available)
- TorchScript export: AVAILABLE
- C array generation: AVAILABLE

## Scripts

### export_dscnn_torchscript.py
Exports a tiny DSCNN as torchscript for host inference smoke.

```bash
python swarm_sense/export/model/export_dscnn_torchscript.py \
    --out-dir swarm_sense/export/model/ \
    --num-classes 13 \
    --in-channels 9 \
    --window-size 512 \
    --hidden-channels 32
```

Outputs:
- `weights/dscnn_tiny.pt` - torchscript model
- `weights/dscnn_tiny_metadata.json` - model metadata

### generate_c_array.py
Converts .pt weights to C header array.

```bash
python swarm_sense/export/model/generate_c_array.py \
    --input swarm_sense/export/model/weights/dscnn_tiny.pt \
    --output swarm_sense/export/model/model_data.h
```

## Model Metadata
- DSCNNBaseline (hidden_channels=32)
- Input: (1, 512, 9) - window=512, channels=9
- Output: (1, 13) - 13 classes
- Parameters: ~50K
- Flash estimate: ~200 KB