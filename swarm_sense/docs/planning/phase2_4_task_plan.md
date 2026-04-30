# Phase 2.4: UCI_HAR Small Real-Data Profiling Sweep

## Goal
Execute a real-data profiling sweep on UCI_HAR with multiple model × representation × bit-budget combinations, validate with compileall + pytest, and document results.

## Constraints
- Dataset: UCI_HAR only (WISDM permission denied, PAMAP2 parser not implemented)
- limit_train: 1024, limit_test: 512
- epochs: 1 (default), max 3
- Models: mlp, cnn1d, dscnn (registry-corrected names — no cnn/lstm)
- Representations: label_only, topk_logits, full_logits, embedding
- Bits: 2, 4, 8, 16
- Output: artifacts/phase2_4_uci_small/ or /tmp (NOT datasets/)

## Current Phase
Phase 2.4 — IN PROGRESS

## Preflight Gate Status

### Risk 1: Model Naming ✅ FIXED
- phase2_4_sweep.yaml had `cnn` and `lstm` (non-existent)
- Corrected to `cnn1d` and `dscnn` per model registry
- Also added `embedding` representation (verified: all 3 models have `.embedding()` method)

### Risk 2: Root task_plan.md
- `swarm_sense/docs/planning/task_plan.md` exists (Phase 2.35 artifact)
- This is NOT the authoritative planning file — authority is docs/planning/current_task.md + progress.md + findings.md
- Root-level `task_plan.md` is not authoritative per AGENTS.md

### Risk 3: Config/local.yaml override
- config/local.yaml overrides UCI_HAR path to hardcoded absolute path
- This is intentional for local dev — user can override via .env

## Phases

### Phase 1: Preflight Gate ✅ (this session)
- [x] compileall
- [x] pytest -q
- [ ] preflight on UCI_HAR
- [ ] config resolution check
- [ ] dry-run

### Phase 2: Execute Sweep
- [ ] Execute (pilot or full based on time)
- [ ] Collect results

### Phase 3: Results Documentation
- [ ] Write phase2_4_results.md
- [ ] Update current_task.md, progress.md, findings.md

## Decisions Made
| Decision | Rationale |
|----------|-----------|
| Models: mlp, cnn1d, dscnn | Per model registry — corrected from lstm/cnn |
| Embedding included | All models have .embedding() method confirmed |
| Output to artifacts/phase2_4_uci_small/ | Per artifacts policy — gitignored |
| pilot subset if 48 runs too slow | 3×1×2 = 6 runs (mlp, label_only+full_logits, bits 4+8) |

## Notes
- planning-with-files skill ACTIVE (hooks installed)
- superpowers skills available
- Root task_plan.md NOT authoritative — do not use
