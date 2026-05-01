# Phase 4.0 TF Lite Environment Report

## Python Version
- Python 3.10.13

## TensorFlow Version Installed
- TensorFlow 2.21.0 (CPU-only, from `pip install "tensorflow>=2.20,<2.22"`)

## Installation Method Used
- Primary method succeeded: `pip install "tensorflow>=2.20,<2.22"`
- No fallback methods were required.

## List of Packages Installed
```
absl-py            2.4.0
astunparse         1.6.3
certifi           2026.4.22
charset-normalizer 3.4.7
flatbuffers       25.12.19
gast               0.7.0
google-pasta       0.2.0
grpcio             1.80.0
h5py               3.14.0
idna               3.13
keras              3.12.1
libclang          18.1.1
markdown-it-py     4.0.0
mdurl              0.1.2
ml-dtypes          0.5.4
namex              0.1.0
numpy              2.2.6
opt-einsum         3.4.0
optree             0.19.0
packaging         26.2
protobuf           7.34.1
Pygments           2.20.0
pyyaml             6.0.3
requests           2.33.1
rich              15.0.0
six                1.17.0
tensorflow         2.21.0
termcolor          3.3.0
typing-extensions  4.15.0
urllib3            2.6.3
wrapt              2.1.2
```

## TFLite Converter
- Available: Yes (`hasattr(tf.lite, 'TFLiteConverter') == True`)

## Warnings
- **oneDNN custom operations**: The TF binary reports oneDNN custom operations are on, which may produce slightly different numerical results due to floating-point round-off errors. This is expected behavior.
- **CPU instruction optimization**: The binary is optimized for AVX2/AVX512 but was not built with flags for AVX512_VNNI, AVX512_BF16, AVX_VNNI, or FMA. This is a performance note, not a functional issue.
- **Python 3.10 compatibility**: Python 3.10.13 is within supported range (>=3.10, <3.13 for TF 2.21). No compatibility risk.

## Venv Location
- `/home/appuser/AutoRole/.venv-tflite`
