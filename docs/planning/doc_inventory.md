# Documentation Inventory

Last updated: 2026-04-26 (Phase 2.06)
Purpose: Audits all markdown files in the repository (excluding llms/, datasets/, .git/, .claude/, legacy/).

## Inventory

| Path | Title / Purpose | Authoritative | Category | Owner | Action | Referenced By |
|------|----------------|---------------|----------|-------|--------|---------------|
| **Root Entrypoints** ||||||||
| `README.md` | Project overview, quick start, current phase, results policy | ✅ Yes | root-entry | all | keep | docs/DOCS_MAP.md |
| `AGENTS.md` | Agent operational rules, skill workflow | ✅ Yes | root-entry | all | keep | docs/DOCS_MAP.md |
| `SPEC.md` | Long-term research specification | ✅ Yes | root-entry | lead | keep | docs/DOCS_MAP.md |
| `PLAN.md` | Long-term phase plan | ✅ Yes | root-entry | lead | keep | docs/DOCS_MAP.md |
| **Active Planning** ||||||||
| `docs/planning/current_task.md` | Current phase/task status | ✅ Yes | active-plan | current | keep | AGENTS.md |
| `docs/planning/progress.md` | Phase completion log | ✅ Yes | active-plan | current | keep | AGENTS.md |
| `docs/planning/findings.md` | Technical judgments, design decisions | ✅ Yes | active-plan | all | keep | AGENTS.md |
| `docs/planning/repo_audit.md` | Phase 0 repository audit results | ✅ Yes | active-audit | Phase 0 | keep | historical ref |
| `docs/planning/cleanup_audit.md` | Phase 1.5 + 2.06 cleanup decisions | ✅ Yes | active-audit | Phase 1.5, 2.06 | keep | historical ref |
| `docs/planning/doc_inventory.md` | This file | ✅ Yes | active-plan | Phase 2.05 | keep | — |
| `docs/planning/phase2_1_plan.md` | Phase 2.1 plan | ✅ Yes | active-plan | Phase 2.05 | keep | docs/DOCS_MAP.md |
| `docs/planning/pruning_audit.md` | Phase 2.06 pruning decisions | ✅ Yes | active-plan | Phase 2.06 | keep | — |
| `docs/planning/structure_refactor_plan.md` | Phase 2.06 structure decisions | ✅ Yes | active-plan | Phase 2.06 | keep | — |
| `docs/planning/literature_notes.md` | Literature notes | ⚠️ Partial | active-plan | research | keep | None |
| **Active Module Docs** ||||||||
| `swarm_sense/README.md` | SwarmSense mainline overview, CLI quick start | ✅ Yes | module-doc | Phase 1+ | keep | docs/DOCS_MAP.md |
| `swarm_sense/datasets/README.md` | Dataset pipeline usage | ✅ Yes | module-doc | Phase 1 | keep | swarm_sense/README.md |
| `swarm_sense/experiments/README.md` | Experiment infrastructure usage | ✅ Yes | module-doc | Phase 2+ | keep | swarm_sense/README.md |
| **Archive / Historical** ||||||||
| `docs/README.md` | Documentation navigation | ✅ Yes (updated) | archive | — | keep | None (orphaned) |
| `docs/archive/README.md` | Archive policy | ✅ Yes | archive | Phase 1.5 | keep | — |
| `docs/archive/briefings/PROJECT_BRIEFING.md` | Historical project overview | ❌ No | archive | Phase 0 | archive | docs/archive/README.md |
| `docs/archive/exploration/argos_legacy.md` | ARGoS legacy notes | ❌ No | archive | Phase 0 | archive | — |
| `docs/archive/exploration/findings_bundle/edge_gateway.md` | Historical edge gateway findings | ❌ No | archive | Phase 0 | archive | — |
| `docs/archive/exploration/findings_bundle/firmware.md` | Historical firmware findings | ❌ No | archive | Phase 0 | archive | — |
| `docs/archive/exploration/findings_bundle/integration_deployment.md` | Historical integration findings | ❌ No | archive | Phase 0 | archive | — |
| `docs/archive/exploration/findings_bundle/llms_datasets.md` | Historical LLM/dataset findings | ❌ No | archive | Phase 0 | archive | — |
| `docs/archive/exploration/findings_bundle/simulation.md` | Historical simulation findings | ❌ No | archive | Phase 0 | archive | — |
| `docs/archive/exploration/findings_phase0_legacy.md` | Phase 0 legacy findings | ❌ No | archive | Phase 0 | archive | — |
| `docs/archive/exploration/progress_phase0_legacy.md` | Phase 0 progress (historical) | ❌ No | archive | Phase 0 | archive | — |
| `docs/archive/exploration/task_plan_legacy.md` | Phase 0 task plan (historical) | ❌ No | archive | Phase 0 | archive | — |
| **Legacy Code Docs** ||||||||
| `legacy/python_sim/` | Migrated deprecated simulation code | ❌ No | legacy | — | migrate | None |
| `legacy/integration_tests/` | Migrated deprecated integration tests | ❌ No | legacy | — | migrate | None |
| `edge_gateway/` | Deferred orchestration skeleton | ❌ No | deferred | — | defer | None |
| `esp32_firmware/` | Deferred ESP32 firmware | ❌ No | deferred | — | defer | None |
| `swarm_firmware/` | Deferred hardware baseline | ❌ No | deferred | — | defer | None |

## Changes Since Phase 2.05

1. `python_sim/` and `integration_tests/` moved to `legacy/`
2. Old results files deleted (python_sim/results/*, integration_tests/paper_data/*)
3. `pruning_audit.md` and `structure_refactor_plan.md` added
4. Root README updated with results policy and legacy/ directory
5. `docs/README.md` updated with new structure

## Summary

| Category | Count | Action |
|----------|-------|--------|
| Authoritative root-entry | 4 | keep |
| Authoritative active-plan | 11 | keep |
| Authoritative module-doc | 3 | keep |
| Archive / historical | 12 | archive (already done) |
| Legacy code | 2 | migrated to legacy/ |
| Deferred | 3 | defer |

## Key Relationships

```
README.md (root)
  ├── AGENTS.md
  ├── SPEC.md
  ├── PLAN.md
  └── docs/DOCS_MAP.md
        ├── swarm_sense/README.md
        │     ├── datasets/README.md
        │     └── experiments/README.md
        └── docs/planning/
              ├── current_task.md
              ├── progress.md
              ├── findings.md
              ├── doc_inventory.md  ← this file
              ├── phase2_1_plan.md
              ├── pruning_audit.md
              ├── structure_refactor_plan.md
              └── repo_audit.md, cleanup_audit.md, literature_notes.md
```

## Cleanup Status

- ✅ python_sim/results/* deleted
- ✅ integration_tests/paper_data/* deleted
- ✅ __pycache__ directories deleted
- ✅ .pytest_cache directories deleted
- ✅ python_sim/ migrated to legacy/
- ✅ integration_tests/ migrated to legacy/
- ✅ edge_gateway/ deferred
- ✅ esp32_firmware/ deferred
- ✅ swarm_firmware/ deferred
- ✅ datasets/ and llms/ confirmed as external mounts (not touched)
- ✅ .gitignore created
