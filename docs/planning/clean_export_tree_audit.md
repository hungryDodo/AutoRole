# Clean Export Tree Audit

## Top-level directories

| Directory | Purpose |
|-----------|---------|
| `docs/` | Project documentation (reports, planning) |
| `edge_gateway/` | Edge gateway Python service for swarm coordination |
| `firmware/` | ESP32s3 firmware project (C/CMake) for Swarmsense device |
| `swarm_sense/` | Main Python package for swarm intelligence experiments |
| `tests/` | Test suite directory |

---

## Empty directories found

### Git internal (normal, keep):
- `.git/branches/` - standard git branch refs directory
- `.git/objects/info/` - git object info directory
- `.git/objects/pack/` - git pack files directory
- `.git/refs/tags/` - git tag refs directory

### Swarmsense code (PLACEHOLDERS - no source files):
These 16 directories are empty but defined as part of the project's structure. They appear to be scaffolding that was never populated.

| Directory | Status | Recommendation |
|-----------|--------|----------------|
| `swarm_sense/experiments/hardware_projection/` | EMPTY | Remove or populate |
| `swarm_sense/experiments/role_emergence/` | EMPTY | Remove or populate |
| `swarm_sense/firmware/components/` | EMPTY | Remove or populate |
| `swarm_sense/firmware/esp32s3/` | EMPTY | Remove or populate |
| `swarm_sense/firmware/host_sim/` | EMPTY | Remove or populate |
| `swarm_sense/models/cnn1d/` | EMPTY | Remove or populate |
| `swarm_sense/models/dscnn/` | EMPTY | Remove or populate |
| `swarm_sense/models/mlp/` | EMPTY | Remove or populate |
| `swarm_sense/models/tcn/` | EMPTY | Remove or populate |
| `swarm_sense/models/tinyhar_like/` | EMPTY | Remove or populate |
| `swarm_sense/protocols/messages/` | EMPTY | Remove or populate |
| `swarm_sense/protocols/quantization/` | EMPTY | Remove or populate |
| `swarm_sense/protocols/role_policy/` | EMPTY | Remove or populate |
| `swarm_sense/tools/export_tflite/` | EMPTY | Remove or populate |
| `swarm_sense/tools/profiling/` | EMPTY | Remove or populate |
| `swarm_sense/tools/report/` | EMPTY | Remove or populate |
| `swarm_sense/export/model/weights/` | EMPTY | Remove or populate |

Note: The model definitions (e.g., `swarm_sense/models/cnn1d.py`, `dscnn.py`) exist at the package level, not in subdirectories. The subdirectories under `models/` appear to be unused scaffolding.

---

## Data files / model files / build artifacts found

### Dataset fixture files (.dat):
- `swarm_sense/datasets/fixtures/pamap2_tiny/Protocol/subject101.dat` (~270KB)
- `swarm_sense/datasets/fixtures/pamap2_tiny/Protocol/subject102.dat` (~270KB)

### CSV data files:
- `docs/planning/phase2_18d_mhealth_oracle_selection_by_subject.csv`
- `docs/planning/phase2_18d_mhealth_per_node_per_subject_f1.csv`
- `docs/planning/phase2_18d_confidence_calibration.csv`
- `docs/planning/phase2_18d_mhealth_per_node_per_class_f1.csv`
- `docs/planning/phase2_18d_margin_calibration.csv`
- `docs/planning/phase2_18d_reliability_train_test_shift.csv`
- `docs/planning/phase2_18d_mhealth_oracle_selection_by_class.csv`
- `swarm_sense/export/router/message_budget.csv`
- `swarm_sense/datasets/fixtures/uci_har_tiny/train/Inertial Signals/*.txt` (9 files)
- `swarm_sense/datasets/fixtures/uci_har_tiny/test/Inertial Signals/*.txt` (9 files)
- `swarm_sense/datasets/fixtures/wisdm_tiny/wisdm_tiny.txt`

### Build artifacts:
- `firmware/esp32s3_swarmsense/partitions.csv` - ESP32 partition table
- `firmware/esp32s3_swarmsense/sdkconfig.old` - ESP32 sdkconfig backup (~86KB)
- `swarm_sense/export/router/host_multinode/multinode_smoke` - compiled binary
- `swarm_sense/export/router/host_smoke/test_margin_router` - compiled binary
- `swarm_sense/export/router/host_transport_replay/transport_replay_smoke` - compiled binary

---

## Directory-by-directory assessment

### edge_gateway/
**Status: ACTIVE CODE**

Files:
- `configs/gateway.yaml` - gateway configuration
- `src/coordinator.py` - coordinator module
- `src/gateway_manager.py` - gateway manager
- `src/gn_aggregator.py` - GNN aggregator
- `src/main.py` - entry point
- `src/monitor.py` - monitoring module
- `tests/__init__.py` - test package

Subdirs: configs/, src/, tests/ - all populated with real code.

---

### swarm_sense/experiments/
**Status: ACTIVE CODE**

README.md present with detailed experiment documentation.

Files at experiment root:
- `analysis/pareto.py` - pareto analysis
- `analysis/__init__.py`
- `common/data_loader.py` - data loading utilities
- `common/node_views.py` - node view utilities
- `common/normalization.py` - normalization utilities
- `communication_rounds/run.py` - communication rounds experiment
- `model_family/run.py` - model family experiment
- `profiling_batch/run.py` - batch profiling experiment
- `representation_rate_distortion/extractor.py`, `multinode.py`, `run.py`
- `selective_communication/run.py` - selective communication experiment
- `specialist_routing/features.py`, `routers.py`, `run.py`, `sweep.py`
- `configs/` - 30+ YAML config files for various experiment phases

Empty subdirs:
- `hardware_projection/` - EMPTY PLACEHOLDER
- `role_emergence/` - EMPTY PLACEHOLDER

---

### swarm_sense/framework/
**DOES NOT EXIST** - No such directory in this repo.

---

### swarm_sense/models/
**Status: PARTIALLY ACTIVE**

Model definitions exist at package level:
- `models/__init__.py`
- `models/cnn1d.py` - CNN1D model
- `models/dscnn.py` - DSCNN model
- `models/mlp.py` - MLP model
- `models/registry.py` - model registry
- `models/tcn.py` - TCN model (file does not exist, only cnn1d.py, dscnn.py, mlp.py, registry.py exist at this level)
- `models/tinyhar_like.py` - TinyHAR-like model

Note: The subdirectories `cnn1d/`, `dscnn/`, `mlp/`, `tcn/`, `tinyhar_like/` are all EMPTY. Model source files live directly under `models/`, not in subdirectories. The subdirectories are unused placeholder scaffolding.

---

### swarm_sense/protocols/
**Status: ACTIVE CODE (gossip subdir only)**

`gossip/` subdir is populated:
- `gossip/__init__.py`
- `gossip/consensus.py` - gossip consensus implementation
- `gossip/message.py` - message types
- `gossip/simulator.py` - gossip simulator
- `gossip/topology.py` - network topology

Empty placeholder subdirs:
- `messages/` - EMPTY PLACEHOLDER
- `quantization/` - EMPTY PLACEHOLDER
- `role_policy/` - EMPTY PLACEHOLDER

---

### swarm_sense/tools/
**Status: EMPTY PLACEHOLDERS**

All three subdirectories are empty:
- `export_tflite/` - EMPTY
- `profiling/` - EMPTY
- `report/` - EMPTY

---

### swarm_sense/firmware/
**Status: EMPTY PLACEHOLDERS (scaffolding only)**

All three subdirectories are empty:
- `components/` - EMPTY
- `esp32s3/` - EMPTY
- `host_sim/` - EMPTY

Note: The actual ESP32 firmware lives under the top-level `firmware/` directory (separate from swarm_sense/firmware/).

---

### firmware/
**Status: ACTIVE CODE (ESP32 project)**

Full ESP32s3 firmware project under `firmware/esp32s3_swarmsense/`:

Files:
- `CMakeLists.txt`
- `README.md`
- `partitions.csv` - partition table
- `sdkconfig.defaults`
- `sdkconfig.old`

Components (all populated):
- `components/swarmsense_model/` - model inference component (CMakeLists, swarmsense_model_stub.c, include/swarmsense_model.h)
- `components/swarmsense_protocol/` - protocol component (CMakeLists, swarmsense_protocol.c, include/swarmsense_protocol.h)
- `components/swarmsense_router/` - router component (CMakeLists, swarmsense_router.c, include/swarmsense_router.h)
- `components/swarmsense_transport/` - transport component (CMakeLists, swarmsense_transport.c, include/swarmsense_transport.h)

Main:
- `main/CMakeLists.txt`
- `main/app_main.c` - main application entry

---

## Summary

| Category | Count |
|----------|-------|
| Total top-level dirs | 5 |
| Empty placeholder dirs | 16 |
| Active populated dirs | 6 |
| Data files (.dat) | 2 |
| CSV data files | 9 |
| Dataset .txt files | ~21 |
| Built binaries | 3 |
| Large build artifacts (sdkconfig.old) | 1 |

**Key findings:**
1. 16 empty directories under `swarm_sense/` represent unused scaffolding - model source files live at package level, not in subdirectories
2. `swarm_sense/models/` subdirs (cnn1d, dscnn, mlp, tcn, tinyhar_like) are all empty but model code exists at `swarm_sense/models/*.py`
3. `swarm_sense/tools/` and `swarm_sense/firmware/` are entirely empty placeholders
4. `swarm_sense/protocols/` has only `gossip/` populated; `messages/`, `quantization/`, `role_policy/` are empty
5. Real ESP32 firmware is under top-level `firmware/`, not `swarm_sense/firmware/`
6. Dataset fixtures contain actual .dat files (~270KB each) for PAMAP2 tiny subset
7. Build artifacts include 3 compiled host test binaries under `swarm_sense/export/router/`

**Recommendation:** Consider removing the 16 empty placeholder directories, as they add confusion about the actual code structure. The model definitions live directly under `swarm_sense/models/` as individual .py files, not in subdirectories.