# GitHub Second Cleanup Plan

**Generated:** 2026-04-30
**Based on:** 4-agent parallel audit + final verification

---

## Tier 1: Must Do Before Push

### 1. Delete empty placeholder directories in swarm_sense/models/

Models are flat `.py` files, not subdirectories. These 5 directories are empty noise.

```bash
rmdir /home/appuser/SwarmSense_clean/swarm_sense/models/cnn1d/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/models/dscnn/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/models/mlp/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/models/tcn/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/models/tinyhar_like/
```

### 2. Delete empty placeholder directories in swarm_sense/experiments/

```bash
rmdir /home/appuser/SwarmSense_clean/swarm_sense/experiments/hardware_projection/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/experiments/role_emergence/
```

### 3. Delete empty placeholder directories in swarm_sense/protocols/

Real code is in `protocols/gossip/`. The other three are empty.

```bash
rmdir /home/appuser/SwarmSense_clean/swarm_sense/protocols/messages/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/protocols/quantization/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/protocols/role_policy/
```

### 4. Delete empty placeholder directories in swarm_sense/tools/

```bash
rmdir /home/appuser/SwarmSense_clean/swarm_sense/tools/export_tflite/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/tools/profiling/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/tools/report/
```

### 5. Delete swarm_sense/firmware/ (misleading empty directory)

Real ESP32 firmware is at `firmware/esp32s3_swarmsense/`, NOT here.

```bash
rmdir /home/appuser/SwarmSense_clean/swarm_sense/firmware/
```

### 6. Delete swarm_sense/export/model/weights/ (empty)

No weight files are checked in.

```bash
rmdir /home/appuser/SwarmSense_clean/swarm_sense/export/model/weights/
```

### 7. Delete edge_gateway/ (legacy, no active imports)

Orchestration scaffold with no references from main codebase. Deferred indefinitely.

```bash
rm -rf /home/appuser/SwarmSense_clean/edge_gateway/
```

### 8. Delete firmware build artifact

```bash
rm -f /home/appuser/SwarmSense_clean/firmware/esp32s3_swarmsense/sdkconfig.old
```

### 9. Delete compiled host smoke test binaries

These are build outputs, not source.

```bash
rm -f /home/appuser/SwarmSense_clean/swarm_sense/export/router/host_multinode/multinode_smoke
rm -f /home/appuser/SwarmSense_clean/swarm_sense/export/router/host_smoke/test_margin_router
rm -f /home/appuser/SwarmSense_clean/swarm_sense/export/router/host_transport_replay/transport_replay_smoke
```

---

## Tier 2: Should Do

### 1. Add swarm_sense/models/README.md

Explain flat file structure (models/ contains `.py` files, not subdirs):

```markdown
# Models

Model implementations live as flat `.py` files in this directory:

- `mlp.py` — MLP baseline
- `cnn1d.py` — 1D CNN baseline
- `dscnn.py` — Depthwise separable CNN
- `registry.py` — Model registry

Weights are not checked in. Use `swarm_sense/export/model/` for the export pipeline.
```

### 2. Add swarm_sense/protocols/gossip/README.md

```markdown
# Protocols

Active protocol implementation is in `gossip/`:
- `simulator.py` — Gossip network simulator
- `consensus.py` — Consensus logic
- `topology.py` — Network topology
- `message.py` — Message types

Sibling directories (`messages/`, `quantization/`, `role_policy/`) are empty placeholders — removed during cleanup.
```

### 3. Run final verification

```bash
cd /home/appuser/SwarmSense_clean
pytest tests/test_dataset_pipeline.py tests/test_dataset_parsers.py \
       tests/test_model_family_smoke.py tests/test_representation_rate_distortion.py \
       tests/test_router_export.py tests/test_swarmsense_protocol.py -q

# Verify no __pycache__ directories remain
find . -type d -name __pycache__ | wc -l  # should be 0

# Verify git status is clean
git status  # should show no modified/untracked files
```

### 4. Verify firmware compiles (optional, requires ESP-IDF)

```bash
cd /home/appuser/SwarmSense_clean/firmware/esp32s3_swarmsense
idf.py build
```

---

## Tier 3: Defer

- **Legacy directories**: `legacy/`, `esp32_firmware/`, `swarm_firmware/` are correctly excluded — do not re-add
- **Dataset download automation**: Manual download is fine for now
- **edge_gateway/ reactivation**: Only if Phase 2.1+ logging/orchestration is needed
- **tools/ population**: Profiling/export/report tools are nice-to-have but not blocking

---

## Recommended Final File List for docs/

### Keep (active planning authority)

| File | Purpose |
|------|---------|
| `AGENTS.md` | Agent rules and skill workflow |
| `SPEC.md` | Long-term research specification |
| `PLAN.md` | Phase plan |
| `docs/DOCS_MAP.md` | Documentation navigation |
| `docs/PROJECT_STRUCTURE.md` | Repository structure guide |
| `docs/planning/current_task.md` | Current phase/task status |
| `docs/planning/progress.md` | Phase completion history |
| `docs/planning/findings.md` | Technical judgments and design decisions |
| `docs/planning/phase2_*.md` | 60+ phase worklog/result files (research record) |

### Keep (historical context — NOT current state)

| File | Purpose |
|------|---------|
| `docs/archive/` | Historical context from Phase 0-1.5 |
| `docs/reports/stage_report_*.md` | Advisor briefings |

### Consider pruning (de-duplicate or superseded)

| File | Issue |
|------|-------|
| `docs/planning/cleanup_audit.md` | Duplicate of structure recommendations |
| `docs/planning/doc_inventory.md` | Obsolete — DOCS_MAP.md replaces it |
| `docs/planning/repo_audit.md` | Phase 0 audit, superseded by recent audits |
| `docs/planning/pruning_audit.md` | Duplicate of structure recommendations |
| `docs/planning/structure_refactor_plan.md` | Obsolete plan, implemented |
| `docs/planning/literature_notes.md` | Loose notes — could merge into `findings.md` |
| `docs/planning/git_status_audit.md` | Phase 0 artifact |

**Recommended pruning command:**
```bash
rm -f /home/appuser/SwarmSense_clean/docs/planning/{cleanup_audit.md,doc_inventory.md,repo_audit.md,pruning_audit.md,structure_refactor_plan.md,git_status_audit.md}
```

### Delete (audit artifacts — generated during cleanup, not research)

| File | Reason |
|------|--------|
| `docs/planning/github_clean_export_worklog.md` | Cleanup worklog — not research record |
| `docs/planning/github_pre_push_audit.md` | Pre-push audit — useful before first push only |
| `docs/planning/clean_export_tree_audit.md` | Tree audit artifact |
| `docs/planning/clean_repo_structure_recommendations.md` | Cleanup recommendation artifact |
| `docs/planning/clean_vs_dirty_migration_audit.md` | Migration audit artifact |
| `docs/planning/migration_and_code_validity_audit.md` | Code validity audit artifact |
| `docs/planning/specific_directory_audits.md` | Directory audit artifact |
| `docs/planning/github_firmware_artifact_audit.md` | Cleanup artifact |
| `docs/planning/github_swarm_sense_structure_audit.md` | Cleanup artifact |
| `docs/planning/github_tests_validity_audit.md` | Cleanup artifact |
| `docs/planning/status_report_worklog.md` | Worklog, not research |

**Delete command:**
```bash
rm -f /home/appuser/SwarmSense_clean/docs/planning/{github_clean_export_worklog.md,github_pre_push_audit.md,clean_export_tree_audit.md,clean_repo_structure_recommendations.md,clean_vs_dirty_migration_audit.md,migration_and_code_validity_audit.md,specific_directory_audits.md,github_firmware_artifact_audit.md,github_swarm_sense_structure_audit.md,github_tests_validity_audit.md,status_report_worklog.md}
```

---

## Final docs/ Structure

After cleanup, `docs/` should contain:

```
docs/
├── DOCS_MAP.md
├── README.md
├── PROJECT_STRUCTURE.md           # NEW — explains project layout
├── archive/                       # Historical context (NOT current state)
│   ├── ... (archived historical docs)
├── planning/                     # Active planning authority
│   ├── current_task.md
│   ├── findings.md
│   ├── progress.md
│   └── phase2_*.md               # Research worklogs/results (keep)
└── reports/                       # Advisor briefings
    └── stage_report_*.md
```

---

## Summary of Actions

| Tier | Actions | Files Affected |
|------|---------|----------------|
| Tier 1 | Remove 16 empty directories, edge_gateway, firmware artifact, 3 compiled binaries | ~25 files/dirs |
| Tier 2 | Add 2 README files, run verification | 2 files |
| Tier 3 | Prune 11 audit artifacts, keep phase worklogs | 11 files |

**Net result:** Clean repo is ready for GitHub push with minimal noise and clear structure.