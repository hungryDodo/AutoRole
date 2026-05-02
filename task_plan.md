# Phase 4.4-v3d: Memory-Safe DS-CNN Redesign + ESP-DL Parallel Feasibility

**Started:** 2026-05-02
**Branch:** phase4.4-v3d-server-memsafe (from origin/main@f4d5d2f)
**Status:** IN PROGRESS

## Background

Phase 4.4-v3c committed INT8 model_data for CNN1D and DS-CNN variants:
- CNN1D small/tiny INT8: peak tensor 16KB → **PASS** ESP32-S3 DRAM
- DS-CNN v2 small/tiny INT8: peak tensor 288KB → **BLOCK** (unchanged vs FP32)
- INT8 quantization does not reduce peak tensor shape for DS-CNN v2
- role_protocol.c encode/decode implemented
- ESP-DL marked as "NO branch" — needs correction to parallel feasibility route

## Phase Goals

1. Analyze why DS-CNN v2 INT8 peak tensor is 288KB (same as FP32)
2. Design memory-safe DS-CNN candidates that reduce activation tensor shapes
3. Generate new DS-CNN INT8 variants with peak < 128KB (ideally < 64KB)
4. Update ESP-DL route from "abandoned/NO" to "parallel feasibility"
5. Update NAS/search strategy to use memory-safe candidates
6. Produce board-candidate list for Windows Phase 4.5

## Tasks

- [ ] Task A: Git sync + branch setup (done)
- [x] Task B: DS-CNN failure analysis ✅ (dscnn-agent, phase4_4_v3d)
- [ ] Task C: Generate memory-safe DS-CNN candidates
- [ ] Task D: Select board candidates + generate model_data
- [ ] Task E: ESP-DL parallel feasibility route correction
- [ ] Task F: Update NAS/search strategy
- [ ] Task G: Tests
- [ ] Task H: Docs status update
- [ ] Task I: Commit and push branch

## Key Constraints

- Use `.venv-tflite` not main Python
- No TensorFlow in main environment
- Do not push to main
- Do not run real board tests
- DS-CNN peak tensor goal: < 128KB (PASS), < 64KB (preferred)

## Decisions

| Decision | Rationale |
|----------|-----------|
| Branch from origin/main@f4d5d2f | Phase 4.4-v3c clean commit |
| CNN1D INT8 is board-ready baseline | 16KB peak, passes DRAM |
| DS-CNN v2 INT8 is memory-blocked | peak 288KB unchanged by INT8 |
| Early pooling/stride2 is primary approach | Reduces temporal resolution |
| ESP-DL is parallel route not abandoned | Not blocking TFLM mainline |

## Errors Encountered

| Error | Attempt | Resolution |
|-------|---------|------------|
| None yet | - | - |