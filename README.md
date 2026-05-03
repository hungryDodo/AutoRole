# SwarmSense Research Repository

**What this is**: Communication-budget-aware collective TinyML sensing on HAR/IMU time-series, using MCU swarms with ESP32-S3 nodes.

**Current phase**: Phase 4.11 (COMPLETED — Final analysis + Pareto decision; CNN1D_SMALL confirmed production default; no new board-test candidates; domain shift blocker identified; subject-disjoint validation fix required)

For full repository structure, see **[docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md)**.

## Quick Start

```bash
# Dataset pipeline (Phase 1)
python -m swarm_sense.datasets.preprocess --dataset synthetic --out /tmp/syn

# Model profiling (Phase 2.0)
python -m swarm_sense.experiments.model_family.run \
    --data /tmp/syn/synthetic_windowed.npz --model mlp --epochs 1 --out /tmp/model_out

# Rate-distortion analysis (Phase 2.0)
python -m swarm_sense.experiments.representation_rate_distortion.run \
    --data /tmp/syn/synthetic_windowed.npz --model mlp --epochs 1 \
    --representations label_only,topk_logits,full_logits \
    --bits 2,4,8 --top-k 2 --out /tmp/rd_out

# Tests
pytest tests/test_dataset_pipeline.py tests/test_dataset_parsers.py \
       tests/test_model_family_smoke.py tests/test_representation_rate_distortion.py -q
```

## Project Structure

```
swarm_sense/         # Python research package
  datasets/          # Parser code + tiny fixtures (NOT real datasets)
  experiments/       # Model/representation profiling experiment CLIs
  models/            # PyTorch model definitions (flat .py files)
  protocols/gossip/  # Gossip consensus protocol (baseline)
  export/            # TorchScript export + C array generation
tests/               # Unit and smoke tests (47 test files)
firmware/esp32s3_swarmsense/  # ESP-IDF ESP32-S3 firmware (Phase 3.4+)
                              # Status LED: swarmsense_status_led component (Phase 3.8)
docs/
  planning/          # Active planning authority (worklogs, findings)
  PROJECT_STRUCTURE.md  # Full repository layout guide
```

## Documentation Hierarchy

For full documentation navigation, see **[docs/DOCS_MAP.md](docs/DOCS_MAP.md)**.

| Document | Responsibility |
|----------|---------------|
| `AGENTS.md` | Agent rules and skill workflow (mandatory reading) |
| `SPEC.md` | Long-term research specification |
| `PLAN.md` | Phase plan (updated at phase boundaries) |
| `docs/planning/current_task.md` | Current phase and task status |
| `docs/planning/progress.md` | Phase completion history |
| `docs/planning/findings.md` | Technical judgments and design decisions |
| `swarm_sense/README.md` | Mainline code overview and CLI usage |

## Active Mainline

- **Main implementation root**: `swarm_sense/`
- **Active planning**: `docs/planning/` (authority over archive for current decisions)
- **Authority documents**: `AGENTS.md`, `SPEC.md`, `PLAN.md`, `docs/planning/*`

## Legacy Boundaries

The following are **excluded from this repo** (present in source but not in clean export):

- `legacy/` — archived argos_sim, python_sim, integration_tests (not credible for current mainline)
- `esp32_firmware/` — legacy Arduino prototype (superseded by `firmware/esp32s3_swarmsense/`)
- `swarm_firmware/` — legacy host_sim/QEMU (superseded by `firmware/esp32s3_swarmsense/`)
- `edge_gateway/` — deferred orchestration concept (removed — had no active imports)
- `datasets/` — external data mount, not in git (13GB+)
- `llms/` — external model assets, not in git (395GB+)

ARGoS was removed from the active tree in Phase 1.5. Legacy archived materials are in git history.

**All experimental results must come from `swarm_sense/` pipeline.**

## Results Policy

**Old experimental results are NOT credible for the new mainline.**

All credible results for the SwarmSense research must come from the `swarm_sense/` pipeline. Do not cite, reference, or build upon results from `legacy/` directories.

## Phase Summary

| Phase | Status | Key outputs |
|-------|--------|-------------|
| Phase 0 | Complete | AGENTS.md, SPEC.md, PLAN.md, repo audit |
| Phase 1 | Complete | Dataset pipeline, UCI HAR/WISDM parsers, synthetic generator |
| Phase 1.5 | Complete | ARGoS removed, docs cleaned, archive policy established |
| Phase 2.0 | Complete | Model family scaffold, RD framework, smoke tests |
| Phase 2.05 | Complete | Documentation governance, DOCS_MAP, skill workflow |
| Phase 2.06 | Complete | Legacy pruned, structure cleaned, .gitignore created |
| Phase 2.1 | Next | Real dataset profiling, batch runs, Pareto analysis |
