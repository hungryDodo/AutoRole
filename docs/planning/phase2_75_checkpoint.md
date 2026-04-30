# Phase 2.75: PAMAP2 Data Access + Git State Stabilization

**Date**: 2026-04-27
**Status**: COMPLETED ✅ — Committed on `swarmsense-har-mainline`

## Local Checkpoint
- **Branch**: `swarmsense-har-mainline`
- **Commit**: `873ca17` — "refactor: establish SwarmSense HAR mainline" (amended to include integration_tests/ deletion)
- **Files**: 116 files changed, 11393 insertions(+), 3293 deletions(-)
- **Staged scope**: active mainline + argos_sim/ deletion + integration_tests/ deletion — all now committed
- **NOT committed** (deferred): esp32_firmware/, swarm_firmware/, legacy/, Dockerfile, docker-compose.yml
- **Working tree**: clean on this branch

## PAMAP2 Access

| Check | Status |
|-------|--------|
| Direct .dat access | NO (UID 1009, mode 0600) |
| ZIP workaround | YES |
| Extracted path | /tmp/swarm_sense_pamap2_extract/ |
| Limited preprocess | 96 windows, 64 train, 32 test, X=(96,512,27), 2 subjects |

**ZIP workaround command**:
```python
import zipfile, tempfile
outer = zipfile.ZipFile('datasets/PAMAP2/pamap2+physical+activity+monitoring.zip')
outer.extract('PAMAP2_Dataset.zip', '/tmp/swarm_sense_pamap2_extract/')
inner = zipfile.ZipFile('/tmp/swarm_sense_pamap2_extract/PAMAP2_Dataset.zip')
inner.extractall('/tmp/swarm_sense_pamap2_extract/')
# Data now at: /tmp/swarm_sense_pamap2_extract/PAMAP2_Dataset/Protocol/
```

**Phase 2.8 readiness**: CAN USE REAL PAMAP2

## Git Status on swarmsense-har-mainline

| Category | Files | Status |
|----------|-------|--------|
| Active source | swarm_sense/** | ✅ COMMITTED |
| Active tests | tests/** | ✅ COMMITTED |
| Active docs | docs/**, AGENTS.md, SPEC.md, PLAN.md, README.md | ✅ COMMITTED |
| Configs | .gitignore | ✅ COMMITTED |
| External data | datasets/** | ✅ in .gitignore, not tracked |
| External llms | llms/** | ✅ in .gitignore, not tracked |
| Deferred | esp32_firmware/, swarm_firmware/, Dockerfile, docker-compose.yml | NOT committed — deferred |
| Legacy | legacy/ | NOT committed — empty dir |
| Deleted | argos_sim/, integration_tests/ | ✅ COMMITTED as deletion (both Phase 1.5) |

## Unresolved (Deferred — Second Checkpoint)
1. esp32_firmware/ — track (Phase 4+ dev) or keep ignored?
2. swarm_firmware/ — track or keep ignored?
3. legacy/ — keep empty directory or delete?
4. Dockerfile, docker-compose.yml — track for reproducibility?
5. A second checkpoint after resolving above?

## Phase 2.8 Command

ZIP workaround and active mainline checkpoint are ready:

```bash
# Extract real PAMAP2 data
python -c "
import zipfile
outer = zipfile.ZipFile('datasets/PAMAP2/pamap2+physical+activity+monitoring.zip')
outer.extract('PAMAP2_Dataset.zip', '/tmp/swarm_sense_pamap2_extract/')
inner = zipfile.ZipFile('/tmp/swarm_sense_pamap2_extract/PAMAP2_Dataset.zip')
inner.extractall('/tmp/swarm_sense_pamap2_extract/')
"

# Run Phase 2.8 with real PAMAP2
# (Phase 2.8 config ready: swarm_sense/experiments/configs/phase2_8_pamap2_multinode_rd.yaml)
```

## Next Prompt Recommendation

```
进入 Phase 2.8（使用真实 PAMAP2 数据执行 multi-node RD）
```