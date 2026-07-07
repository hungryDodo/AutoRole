# Phase 4.11 Plan: Real-Shape NAS + Domain-Shift Diagnosis + Parser API Cleanup

**Generated**: 2026-05-03
**Branch**: `phase4.10-real-pamap2-validation`
**Previous phase**: Phase 4.10-v1 (Real PAMAP2 Data Unblock + NAS Real-Data Validation)

---

## Phase 4.10 Summary

- Real PAMAP2 data validation complete
- CNN1D_SMALL remains production default (val F1=0.9396, latency=38615us)
- dscnn_tiny_stride4 shows +0.3% val F1 but needs repeat verification
- NAS candidates broken due to [128,9] vs [100,27] shape mismatch
- Subject 108 test F1 much lower than val F1 (domain shift)

---

## P0/P1 Blockers from Phase 4.10

| Blocker | Severity | Description |
|----------|----------|-------------|
| NAS dimension mismatch | P0 | Hardcoded [128,9] vs real [100,27] |
| Domain shift | P1 | Val high / Test low on subject 108 |
| Parser API mismatch | P1 | Class vs function export |

---

## Phase 4.11 Parallel Workstreams

### Workstream 1: NAS Shape Fix

**Owner**: Phase 4.11 Layer 1
**Blocked by**: P0 NAS dimension mismatch

- Audit all hardcoded `[128, 9]` references in NAS configs and search runner
- Update shape-aware search runner to use `[100, 27]` (100 timesteps, 27 channels)
- Re-run NAS with correct real shape
- Target: 1000 sampled, top-50 candidates
- If shape fix succeeds: proceed to real-shape NAS training
- If shape fix fails: document root cause, do not proceed to NAS training

**Key files to audit**:
- `nas_candidate_*.yaml` configs
- Search runner input shape definitions
- Any shape hardcoded in train scripts

---

### Workstream 2: Domain Shift Diagnosis

**Owner**: Phase 4.11 Layer 2
**Blocked by**: P1 Domain shift

- Per-subject label distribution analysis
- Feature mean/std per subject
- Class coverage per subject
- Recommendation: leave-one-subject-out sweep?
- Document root cause of val/test F1 gap

**Acceptance**: Written diagnosis with class-coverage table and actionable recommendation.

---

### Workstream 3: Parser API Fix

**Owner**: Phase 4.11 Layer 1
**Blocked by**: P1 Parser API mismatch

- Add `CWRUParser` class export to parser module
- Add `MHEALTHParser` class export to parser module
- Preserve function API compatibility (backward compat)
- Fix Phase 4.9 test failures
- Verify: `from datasets import CWRUParser, MHEALTHParser` imports OK

**Note**: Phase 4.9 tests were failing due to class vs function export mismatch. This must be resolved before Phase 4.9 tests can pass.

---

### Workstream 4: Baseline Repeat

**Owner**: Phase 4.11 Layer 1
**Not blocked** (independent of workstreams 1-3)

- 2 seeds, 10 epochs for CNN1D_SMALL and dscnn_tiny_stride4
- Verify +0.3% F1 difference is real vs noise
- Use `[100, 27]` shape (not `[128, 9]`)

**Acceptance**: Statistical statement on whether +0.3% is reproducible.

---

### Workstream 5: Planning Docs

**Owner**: Phase 4.11 Docs-Planning-Agent

- This plan document
- Execution readiness checklist at `docs/planning/phase4_11_workstreams/planning/phase4_11_execution_readiness.md`

---

## Python Environment Policy

- **TRAINING**: `/opt/conda/bin/python` (PyTorch 2.2.1 + CUDA)
- **ESP-IDF**: `source ~/esp/esp-idf/export.sh` only for firmware
- **No mixing**: Do not install ML packages into ESP-IDF Python environment

---

## Data Access

- **PAMAP2**: `/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset/Protocol/`
- **AUTOROLE_DATA_ROOT**: `/home/appuser/projects/datasets`
- **No dataset copy**: Do not copy raw data into workspace
- **No commit of raw data**: Raw PAMAP2 data must never be committed

---

## Success Criteria

- [ ] NAS candidates use `[100, 27]` shape (not `[128, 9]`)
- [ ] Parser tests pass (`CWRUParser`, `MHEALTHParser` import OK)
- [ ] Domain shift diagnosis complete with recommendations
- [ ] Baseline repeat confirms or refutes +0.3% difference
- [ ] Real-shape NAS training completed (if shape fix succeeds)
- [ ] New Pareto decision generated
- [ ] Phase 4.11 completion report written

---

## No-Data-Commit Rule

Raw PAMAP2 data must never be committed. Only summaries, configs, and accuracy tables.

---

## Layer Definitions

| Layer | Description |
|-------|-------------|
| Layer 0 | Data access and parser preflight |
| Layer 1 | Training (NAS + baselines) |
| Layer 2 | Analysis (Pareto, domain shift diagnosis) |
| Layer 3 | Board deployment and firmware |
