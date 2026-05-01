# Phase 4.0 Environment Baseline

Date: 2026-05-01

## Main Python Environment

```
Python: 3.10.13
pip: 26.0.1 from /opt/conda/lib/python3.10/site-packages/pip
executable: /opt/conda/bin/python
numpy: 1.26.3
torch: 2.11.0+cu130
tensorflow: NOT INSTALLED — expected, will use isolated venv
```

## Policy

- TensorFlow will NOT be installed in main environment via pip
- TensorFlow is only installed in .venv-tflite (isolated venv)
- Main env must remain clean for existing PyTorch-based experiments
- All model export runs via .venv-tflite/bin/python

## Main Environment pytest Status

[To be filled after docs-test-agent completes]

## TF Lite Venv Packages

```
tensorflow        2.21.0
numpy            2.2.6
pyyaml           6.0.3
keras            3.12.1
```

## Venv Location
- `/home/appuser/AutoRole/.venv-tflite`
