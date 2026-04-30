# Models

Models are implemented as **flat `.py` files** in this directory — not as subdirectories.

## Active Models

| File | Description |
|------|-------------|
| `cnn1d.py` | 1D-CNN model for HAR |
| `dscnn.py` | Depthwise Separable CNN |
| `mlp.py` | Multi-Layer Perceptron baseline |
| `registry.py` | Model registry and loader |

## Empty Model Directories

The following subdirectories existed in older versions but are now empty and were removed:
`cnn1d/`, `dscnn/`, `mlp/`, `tcn/`, `tinyhar_like/`

Model code lives directly in `*.py` files in this directory.

## Weights

Model weights are **not checked into git**. Use the export pipeline to generate weights:
```
python -m swarm_sense.export.model
```

## No subdirectories

This directory intentionally uses a flat structure (one `.py` file per model) rather than nested packages. This keeps the model definitions lightweight and importable without package complexity.
