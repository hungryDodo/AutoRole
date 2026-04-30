# Migration Diff & Code Validity Audit

## Part 1: Migration Diff

### Dirs in SOURCE but NOT in CLEAN (intentional exclusions)

| Directory | Reason |
|-----------|--------|
| `datasets/` | Docker volume mount / external asset — not part of mainline source tree |
| `llms/` | Docker volume mount / external asset — not part of mainline source tree |
| `.claude/` | Claude Code internal metadata — not relevant to SwarmSense project |
| `esp32_firmware/` | Deferred to Phase 4+ (hardware-specific, not yet integrated) |
| `swarm_firmware/` | Deferred to Phase 4+ (hardware-specific, not yet integrated) |
| `legacy/` | Explicitly archived/differentiated from active code paths |
| `argos_sim/` | ARGoS simulation framework — deleted (D in git status) |
| `integration_tests/` | Deleted (D in git status) — sim-to-real validation deprecated |

### Dirs in CLEAN but NOT in SOURCE (newly created/preserved)

| Directory | Status |
|-----------|--------|
| `docs/` | Active documentation tree |
| (no other new dirs) | — |

### Dirs in both

- `docs/` — active
- `edge_gateway/` — deferred/legacy
- `firmware/` — active (ESP32 firmware)
- `swarm_sense/` — active core
- `tests/` — active

---

## Part 2: Code Validity

### edge_gateway/

**Status: Legacy/Placeholder (Deferred)**

**Evidence:**
- `gateway_manager.py`: Skeleton class with `TODO: implement Raft/Paxos` — no real election logic
- `gn_aggregator.py`: Skeleton with `TODO: implement actual GNN aggregation` — returns dummy dict
- `coordinator.py`: Manages node registration but no real coordination
- `monitor.py`: Tracks node status dict but no actual monitoring implementation

**References:** Not imported anywhere in `swarm_sense/` or `tests/`. Only appears in planning docs and `docs/archive/`.

**Conclusion:** This is scaffolding for a future centralized logging/orchestration role. All modules are stubs with TODOs. Not active code.

---

### swarm_sense/protocols/

| Subdirectory | Status | Evidence |
|-------------|--------|----------|
| `protocols/gossip/` | **Active** | `__init__.py` exports real classes: `GossipSimulator`, `Topology`, `consensus functions`. Files: `simulator.py` (27KB), `consensus.py` (18KB), `topology.py` (5.6KB), `message.py` (2.8KB). Used by `experiments/communication_rounds/run.py`. |
| `protocols/messages/` | **Empty placeholder** | Directory exists but contains no files |
| `protocols/quantization/` | **Empty placeholder** | Directory exists but contains no files |
| `protocols/role_policy/` | **Empty placeholder** | Directory exists but contains no files |

**Conclusion:** Only `gossip/` is active. The other three protocol subdirectories are empty scaffolding.

---

### swarm_sense/models/

| File | Status | Evidence |
|------|--------|----------|
| `mlp.py` | **Real** | `MLPBaseline` class with full forward/embedding methods, registered at import time |
| `cnn1d.py` | **Real** | `CNN1DBaseline` class with full forward/embedding methods |
| `dscnn.py` | **Real** | `DSCNNBaseline` (Depthwise Separable CNN) class with full forward/embedding methods |
| `registry.py` | **Real** | `register_model`, `get_model_info`, `list_models` — working registry pattern |
| Subdirs: `mlp/`, `cnn1d/`, `dscnn/`, `tcn/`, `tinyhar_like/` | **Empty** | All are empty directories (no `__init__.py` or other files) |

**Used by:** `experiments/model_family/run.py`, `experiments/communication_rounds/run.py`, `experiments/specialist_routing/run.py`, `experiments/selective_communication/run.py`, `experiments/representation_rate_distortion/run.py`, `experiments/representation_rate_distortion/multinode.py`, `tests/test_model_family_smoke.py`, `tests/test_dscnn_host_inference_smoke.py`, `swarm_sense/export/model/export_dscnn_torchscript.py`.

**Conclusion:** All 4 model files are real implementations. 5 subdirectories (`mlp/`, `cnn1d/`, `dscnn/`, `tcn/`, `tinyhar_like/`) are empty placeholders.

---

### swarm_sense/experiments/

**Evidence from `experiments/README.md`:** Detailed documentation covering Phase 2+ experiments (rate-distortion, specialist routing, communication rounds).

| run.py | Status | Notes |
|--------|--------|-------|
| `model_family/run.py` | **Active** | Trains/evaluates MLP/CNN1D/DS-CNN |
| `representation_rate_distortion/run.py` | **Active** | Single-node RD evaluation |
| `representation_rate_distortion/multinode.py` | **Active** | Multi-node RD evaluation with fusion |
| `communication_rounds/run.py` | **Active** | R-round gossip/consensus simulation |
| `selective_communication/run.py` | **Active** | Selective communication policies |
| `specialist_routing/run.py` | **Active** | Specialist router evaluation |
| `profiling_batch/run.py` | **Active** | Batch sweep orchestration |

**Other components:**
- `configs/` — YAML config templates for batch runs (active)
- `common/data_loader.py`, `common/node_views.py` — data pipeline utilities (active)
- `analysis/pareto.py` — result analysis tool (active)

**Conclusion:** All `run.py` files exist and are active. The experiments system is fully implemented.

---

### swarm_sense/tools/

| Subdirectory | Status |
|-------------|--------|
| `tools/profiling/` | **Empty** |
| `tools/export_tflite/` | **Empty** |
| `tools/report/` | **Empty** |

**Conclusion:** All three `tools/` subdirectories are empty placeholders.

---

## Verdict per Directory

| Directory | Verdict | Rationale |
|-----------|---------|-----------|
| `docs/` | **Keep** | Active documentation |
| `edge_gateway/` | **Mark as Legacy** | Skeleton stubs, no active imports, deferred by planning docs |
| `firmware/` | **Keep** | Active ESP32 firmware |
| `swarm_sense/` | **Keep** | Core active code |
| `swarm_sense/protocols/gossip/` | **Keep** | Active, heavily used in experiments |
| `swarm_sense/protocols/messages/` | **Remove** | Empty placeholder directory |
| `swarm_sense/protocols/quantization/` | **Remove** | Empty placeholder directory |
| `swarm_sense/protocols/role_policy/` | **Remove** | Empty placeholder directory |
| `swarm_sense/models/` (files) | **Keep** | Real implementations, widely used |
| `swarm_sense/models/mlp/` | **Remove** | Empty directory |
| `swarm_sense/models/cnn1d/` | **Remove** | Empty directory |
| `swarm_sense/models/dscnn/` | **Remove** | Empty directory |
| `swarm_sense/models/tcn/` | **Remove** | Empty directory |
| `swarm_sense/models/tinyhar_like/` | **Remove** | Empty directory |
| `swarm_sense/experiments/` | **Keep** | All run.py files active, well-documented |
| `swarm_sense/tools/profiling/` | **Remove** | Empty placeholder |
| `swarm_sense/tools/export_tflite/` | **Remove** | Empty placeholder |
| `swarm_sense/tools/report/` | **Remove** | Empty placeholder |
| `tests/` | **Keep** | Active test suite |

---

## Summary

**Migration:** 8 directories intentionally excluded (datasets, llms, esp32_firmware, swarm_firmware, legacy, argos_sim, integration_tests, .claude). No new directories created in CLEAN.

**Code validity:** Core `swarm_sense/` and `tests/` are fully active. `edge_gateway/` is legacy scaffold. Several empty placeholder subdirectories exist under `swarm_sense/protocols/`, `swarm_sense/models/`, and `swarm_sense/tools/` that should be removed to avoid confusion.

**Files created/updated:** None — only this audit report generated.