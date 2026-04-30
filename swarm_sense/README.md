# SwarmSense Mainline

**What this is**: Active implementation mainline for communication-budget-aware collective TinyML sensing.

**NOT responsible for**: Global governance (see `AGENTS.md`), long-term phase planning (see `PLAN.md`), or archive content (see `docs/archive/`).

## Directory Structure

```
config/                # Config templates (project.example.yaml, local.yaml)
datasets/              # Phase 1: registry, parsers, synthetic generator, preprocess CLI
experiments/            # Phase 2+: model/representation profiling
  common/              # Shared utilities (data loader)
  model_family/        # Model training CLI
  representation_rate_distortion/  # RD analysis CLI
  configs/             # YAML config templates
models/                # PyTorch model implementations and registry
protocols/             # Communication protocol and role-policy experiments
firmware/              # ESP32-S3 firmware (Phase 4+)
tools/                 # Profiling, export, and reporting tools
```

## Configuration

All paths use environment variables. Copy `.env.example` to `.env` and configure:

```bash
# Required env vars
export SWARM_SENSE_UCI_HAR_PATH=/path/to/UCI_HAR_Dataset
export SWARM_SENSE_WISDM_PATH=/path/to/WISDM_ar_v1.1
export SWARM_SENSE_ARTIFACTS_DIR=/tmp/swarm_sense_artifacts

# For profiling runs
export SWARM_SENSE_UCI_HAR_NPZ_PATH=/tmp/uci_har_preprocessed/uci_har_windowed.npz
```

The `config/project.example.yaml` defines all placeholders with fallback candidates.

## Quick Start

### Phase 1: Dataset Pipeline

```bash
# Synthetic smoke
python -m swarm_sense.datasets.preprocess --dataset synthetic --out /tmp/syn

# UCI HAR tiny fixture (no download required)
python -m swarm_sense.datasets.preprocess --dataset uci_har \
    --input swarm_sense/datasets/fixtures/uci_har_tiny --out /tmp/uci

# WISDM tiny fixture (no download required)
python -m swarm_sense.datasets.preprocess --dataset wisdm \
    --input swarm_sense/datasets/fixtures/wisdm_tiny --out /tmp/wisdm
```

### Phase 2: Model and Representation Profiling

```bash
# Model family smoke run
python -m swarm_sense.experiments.model_family.run \
    --data /tmp/syn/synthetic_windowed.npz --model mlp --epochs 1 \
    --out /tmp/model_out

# Rate-distortion analysis
python -m swarm_sense.experiments.representation_rate_distortion.run \
    --data /tmp/syn/synthetic_windowed.npz --model mlp --epochs 1 \
    --representations label_only,topk_logits,full_logits \
    --bits 2,4,8 --top-k 2 --out /tmp/rd_out
```

## Testing

```bash
pytest tests/test_dataset_pipeline.py tests/test_dataset_parsers.py \
       tests/test_model_family_smoke.py tests/test_representation_rate_distortion.py -q
```

## Module Docs

- `datasets/README.md` — Dataset pipeline: preprocess, download, parser usage, fixture format
- `experiments/README.md` — Experiment infrastructure: model_family CLI, RD CLI, configs

## Current Phase

Phase 2.3 complete. Next: Phase 2.4 (real-data profiling sweep, 36 combinations).
