# Phase 4.10 Python Environment Decision

## Python Executables Audited

| Python | Path | Version |
|--------|------|--------|
| `python` (default) | `/home/appuser/.espressif/python_env/idf6.0_py3.10_env/bin/python` | Python 3.10.13 |
| `python3` | `/home/appuser/.espressif/python_env/idf6.0_py3.10_env/bin/python3` | Python 3.10.13 |
| Conda python | `/opt/conda/bin/python` | Python 3.10.13 |

## Environment Variables

| Variable | Value |
|----------|-------|
| `PATH` | (includes both idf env and conda bin) |
| `PYTHONPATH` | `/home/appuser/projects/AutoRole` |
| `IDF_PYTHON_ENV_PATH` | `/home/appuser/.espressif/python_env/idf6.0_py3.10_env` |

## Package Availability

| Package | IDF Python (idf6.0_py3.10_env) | Conda Python (/opt/conda/bin/python) |
|---------|--------------------------------|--------------------------------------|
| numpy | MISSING | 1.26.3 |
| scipy | MISSING | MISSING |
| pandas | MISSING | MISSING |
| sklearn | MISSING | MISSING |
| matplotlib | MISSING | MISSING |
| yaml | 6.0.3 | 6.0.1 |
| tqdm | 4.67.3 | 4.65.0 |
| pytest | MISSING | 9.0.3 |
| torch | MISSING | 2.2.1 |

## CUDA Availability (Conda Python)

- torch.cuda available: True
- torch device count: 8
- device0: NVIDIA GeForce RTX 4090

## Chosen Training Python

**Use `/opt/conda/bin/python` for all training, NAS, dataset processing, and PyTorch commands.**

Rationale:
- Conda python has torch with CUDA support (RTX 4090, 8 GPUs)
- Conda python has numpy, pytest, tqdm
- IDF python is for ESP-IDF/idf.py work only

## Chosen IDF Workflow

**IDF Python**: `/home/appuser/.espressif/python_env/idf6.0_py3.10_env/bin/python`
- Use `idf.py` and ESP-IDF commands with the IDF-managed python env
- Do NOT use conda python for IDF work

## .venv-autorole

**.venv-autorole is NOT needed.** The conda environment at `/opt/conda` provides all required training packages. No additional virtual environment is required for training work.

## Explicit Instruction

For training commands, always use:

```bash
/opt/conda/bin/python your_training_script.py
```

Or source the helper script:

```bash
source /home/appuser/projects/AutoRole/scripts/use_training_python.sh
```

This ensures:
- `AUTOROLE_TRAINING_PYTHON=/opt/conda/bin/python`
- `PYTHONPATH` includes the AutoRole project root
