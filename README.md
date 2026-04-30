# SwarmSense Research Repository

**What this is**: Communication-budget-aware collective TinyML sensing on HAR/IMU time-series, using MCU swarms with ESP32-S3 nodes.

**Current phase**: Phase 2.06 complete. Phase 2.1 (real dataset profiling) is next.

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
swarm_sense/         # Active mainline implementation
  datasets/          # Phase 1: data pipeline, parsers, fixtures
  experiments/       # Phase 2+: model/representation profiling CLIs
  models/            # PyTorch model implementations
  protocols/         # Communication protocol experiments
  firmware/          # ESP32-S3 firmware (Phase 4+)
  tools/             # Profiling and reporting tools
tests/               # Active smoke tests
docs/
  planning/          # Active planning authority
  archive/          # Historical reference only
legacy/              # Deprecated code (no active references)
  python_sim/        # Old ARGoS/Python simulation
  integration_tests/ # Old sim-to-real pipeline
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

The following directories are **deprecated** and not active algorithm-development mainline:

- `legacy/` — migrated deprecated code (python_sim, integration_tests)
  - These directories have no active references and are kept for historical reference only
  - **All experimental results from these directories are NOT credible for the new mainline**
- `edge_gateway/` — deferred (potential future logging/orchestration use)
- `esp32_firmware/` — deferred (Phase 4+ hardware profiling)
- `swarm_firmware/` — deferred (Phase 4+ hardware baseline)
- `datasets/` — external data mount (not our code)
- `llms/` — external model assets (not our code)

ARGoS was removed from the active tree in Phase 1.5; historical context is in `docs/archive/` and git history.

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
