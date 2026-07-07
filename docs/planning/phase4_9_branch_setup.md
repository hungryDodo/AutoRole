# Phase 4.9 Branch Setup

**Date:** 2026-05-03
**Repo:** /home/appuser/AutoRole
**Remote:** git@github.com:hungryDodo/AutoRole.git

## Branch Information

| Item | Value |
|------|-------|
| Branch | `phase4.9-parallel-system-expansion` |
| Base | `main` @ `42e0116` |
| HEAD | `42e0116` (branch created, no new commits yet) |
| Push status | Pushed to `origin/phase4.9-parallel-system-expansion` |
| Remote tracking | Set up |

## Git Commands

```bash
git checkout -B phase4.9-parallel-system-expansion
git push -u origin phase4.9-parallel-system-expansion
```

## Phase 4.8 Conclusion (Base State)

| Model | Latency | Macro F1 | Status |
|-------|---------|----------|--------|
| CNN1D_SMALL_INT8 | 38,615μs | 0.9467 | **Production default** |
| CNN1D_TINY_INT8 | 38,619μs | 0.7349 | Not viable — accuracy gap |
| dscnn_memsafe_tiny_stride4_int8 | 85,904μs | 0.9345 | Not viable — slower AND less accurate |
| dscnn_memsafe_micro_int8 | 98,919μs | 0.7851 | Not viable |
| DS-CNN_V2_TINY_INT8 | 340,380μs | 0.9446 | Not viable — too slow |

**Phase 4.7b proxy reversal confirmed:** CNN1D_SMALL wins on both latency AND accuracy.

## Phase 4.9 Workstreams

| # | Workstream | Agent | Status |
|---|------------|-------|--------|
| B | NAS/Search | nas-search-agent | Running |
| C | TFLM+ESP-NN export | nas-search-agent | Running |
| D | ESP-DL parallel route | espdl-flash-agent | Running |
| E | Role system | role-system-agent | Running |
| F | Flash/MoE/PSRAM | espdl-flash-agent | Running |
| G | Dataset expansion | role-system-agent | Running |
| H | Partition layout | espdl-flash-agent | Running |
| I | Communication | communication-agent | Running |
| J | Literature review | communication-agent | Running |
| K | Tests | docs-test-agent | Running |
| L | Planning docs | docs-test-agent | Running |
| M | Commit & push | docs-test-agent | Pending |

## Phase 4.9 Goals

1. **NAS/Search**: Systematic candidate generation beyond hand-designed models
2. **Dual runtime**: TFLM+ESP-NN (production) and ESP-DL+ESP-PPQ (parallel)
3. **Role system**: Perception + computation role differentiation
4. **Flash model store**: Shared backbone + role heads architecture
5. **PSRAM/MoE**: Hot/cold expert offload policy
6. **Datasets**: HAR (PAMAP2/MHEALTH/UCI) + industrial fault (CWRU)
7. **Communication**: ESP-NOW/UDP/BLE transport abstraction
8. **Literature**: TinyML NAS, PSRAM loading, MoE for MCU

## Rules

- **Do NOT push to main**
- **Do NOT force push**
- Commit per coherent workstream
- Only `phase4.9-parallel-system-expansion` gets pushed
- No datasets, build artifacts, or large files committed