# SwarmSense Repository Structure

## Overview

SwarmSense is a research repository for communication-budget-aware collective TinyML sensing on HAR/IMU time-series using MCU swarms with ESP32-S3 nodes. The project studies how distributed nodes can exchange low-bit task-relevant representations under limited communication budgets to approach global fusion performance.

**Current phase**: Phase 3.5 (ESP-IDF task pipeline smoke tested, Phase 3.6 real hardware testing pending)

## Top-Level Directories

| Directory | Purpose |
|-----------|---------|
| `swarm_sense/` | Python research package — datasets, models, experiments, protocols, export pipeline |
| `firmware/` | ESP32-S3 ESP-IDF firmware — active Phase 3.4+ implementation |
| `tests/` | Unit and smoke tests for all subsystems (47 test files) |
| `docs/` | Design documents, reports, and planning worklogs |
| `docker-compose.example.yml` | Optional development environment (no secrets) |

## Project Flow

```
datasets → Python experiments → router/model selection → export → firmware component → ESP32-S3 tests
     ↑___________↑_______________↑_________________↑
        (parser code)     (TorchScript export)    (C router component)
```

## What IS Included

- **Dataset parsers** (NOT real data): `swarm_sense/datasets/` contains parsers for UCI HAR, WISDM, PAMAP2, MHEALTH, Opportunity with tiny fixtures (~270KB each)
- **Model code**: `swarm_sense/models/` — MLP, CNN1D, DS-CNN implementations as flat `.py` files (not subdirectories)
- **Experiment runners**: `swarm_sense/experiments/` — model_family, communication_rounds, representation_rate_distortion, specialist_routing, selective_communication, profiling_batch
- **Protocol simulators**: `swarm_sense/protocols/gossip/` — gossip consensus, topology, message types, simulator
- **Exported C code**: `swarm_sense/export/router/` — TorchScript export, C array generation, host smoke tests
- **ESP-IDF firmware**: `firmware/esp32s3_swarmsense/` — router, protocol, transport, model components for ESP32-S3

## What is NOT Included

- **Real datasets**: `datasets/` is a Docker volume mount, excluded from git (13GB+)
- **Large model weights**: `llms/` is a Docker volume mount, excluded from git (395GB+)
- **Build artifacts**: ESP-IDF build output, compiled binaries (`.bin`, `.elf`, `.a`), Python `__pycache__/` are all gitignored
- **Old firmware prototypes**: `esp32_firmware/`, `swarm_firmware/` are legacy/deferred
- **ARGoS simulation**: `legacy/` contains archived argos_sim, python_sim, integration_tests (not credible for current mainline)
- **Agent state**: `.claude/` contains Claude Code internal state, excluded from git

## Key Distinctions

| Path | Reality |
|------|---------|
| `swarm_sense/datasets/` | Parser code + tiny fixtures (NOT real HAR datasets) |
| `firmware/esp32s3_swarmsense/` | Current ESP-IDF target (NOT legacy esp32_firmware/ or swarm_firmware/) |
| `swarm_sense/models/*.py` | Flat files — `mlp.py`, `cnn1d.py`, `dscnn.py`, `registry.py` (NOT in subdirs) |
| `swarm_sense/protocols/gossip/` | All active protocol code (sibling subdirs removed as empty) |
| `docs/planning/` | Active planning authority (phase worklogs, findings, progress) |

## Directory Map

```
swarm_sense/
├── __init__.py
├── config.py          # Central configuration
├── config/            # YAML config templates
├── datasets/
│   ├── parsers/       # UCI HAR, WISDM, PAMAP2, MHEALTH, Opportunity
│   └── fixtures/      # Tiny sample data (subject101/102.dat, UCI HAR txt files)
├── experiments/
│   ├── model_family/run.py
│   ├── communication_rounds/run.py
│   ├── representation_rate_distortion/{run.py, extractor.py, multinode.py}
│   ├── specialist_routing/{run.py, routers.py, features.py, sweep.py}
│   ├── selective_communication/run.py
│   ├── profiling_batch/run.py
│   ├── configs/       # 30+ YAML config templates
│   └── common/       # data_loader, node_views, normalization
├── models/            # FLAT .py files (mlp.py, cnn1d.py, dscnn.py, registry.py)
├── protocols/gossip/  # simulator, consensus, topology, message
└── export/            # TorchScript export, C array gen, host smoke tests

firmware/esp32s3_swarmsense/
├── CMakeLists.txt
├── partitions.csv
├── sdkconfig.defaults
├── main/app_main.c
└── components/
    ├── swarmsense_model/     # TFLite inference wrapper (stub)
    ├── swarmsense_router/    # C router (active — margin_router_v2)
    ├── swarmsense_protocol/  # Protocol state machine
    └── swarmsense_transport/ # RX/TX, message queue (stub)

tests/               # 47 test files covering all subsystems
docs/
├── DOCS_MAP.md      # Documentation navigation
├── README.md
├── PROJECT_STRUCTURE.md  # This file
└── planning/        # Active planning (phase worklogs, findings, progress)
    ├── current_task.md
    ├── findings.md
    ├── progress.md
    └── phase2_*.md  # Phase worklog/result files
```

## Active Planning Files

The authoritative planning documents live in `docs/planning/`:

- `AGENTS.md` — Agent rules and skill workflow (mandatory reading)
- `SPEC.md` — Long-term research specification
- `PLAN.md` — Phase plan (updated at phase boundaries)
- `docs/planning/current_task.md` — Current phase and task status
- `docs/planning/progress.md` — Phase completion history
- `docs/planning/findings.md` — Technical judgments and design decisions
- `swarm_sense/README.md` — Mainline code overview and CLI usage

## Legacy Boundaries

The following are **excluded from this repo** (not present):

- `legacy/` — archived argos_sim, python_sim, integration_tests (not credible for current mainline)
- `esp32_firmware/` — legacy Arduino prototype (superseded by firmware/esp32s3_swarmsense/)
- `swarm_firmware/` — legacy host_sim/QEMU (superseded by firmware/esp32s3_swarmsense/)
- `edge_gateway/` — removed (was deferred orchestration concept, no active imports)
- `datasets/` — external data mount (13GB+, not in git)
- `llms/` — external model assets (395GB+, not in git)

## Quick Start

```bash
# Dataset pipeline
python -m swarm_sense.datasets.preprocess --dataset synthetic --out /tmp/syn

# Model profiling
python -m swarm_sense.experiments.model_family.run \
    --data /tmp/syn/synthetic_windowed.npz --model mlp --epochs 1 --out /tmp/model_out

# Rate-distortion analysis
python -m swarm_sense.experiments.representation_rate_distortion.run \
    --data /tmp/syn/synthetic_windowed.npz --model mlp --epochs 1 \
    --representations label_only,topk_logits,full_logits \
    --bits 2,4,8 --top-k 2 --out /tmp/rd_out

# Tests
pytest tests/test_dataset_pipeline.py tests/test_dataset_parsers.py \
       tests/test_model_family_smoke.py tests/test_representation_rate_distortion.py -q
```