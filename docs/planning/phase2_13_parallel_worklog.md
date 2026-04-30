# Phase 2.13 Parallel Worklog: Logit-Preserving Consensus + Self-Residual Mixing

**Date**: 2026-04-28
**Status**: IN PROGRESS
**Branch**: `feat/phase2-13-logit-consensus` (from ff53631 Phase 2.12b)

## Context

Phase 2.12b confirmed: label-consensus policies produce IDENTICAL F1 regardless of weighting (naive_average, confidence_weighted, reliability_weighted all identical).

**Key finding**: Communication harm comes from LABEL COMPRESSION in label-consensus gossip, NOT from DSCNN/PAMAP2 being unsuitable for communication.

**Phase 2.13 Core Hypothesis**: If we replace label-voting with logit-preserving consensus + self-residual mixing, we can maintain or improve R=0 performance.

## Phase 2.13 Tasks

| Task | Description | Status |
|------|-------------|--------|
| A | Fix Phase 2.12b conclusion boundary in docs | PENDING |
| B | Implement logit-preserving consensus policies | PENDING |
| C | Integrate self-residual alpha sweep into run.py | PENDING |
| D | Create phase2_13_config | PENDING |
| E | Dry-run + execute | PENDING |
| F | Analysis + phase2_13_results.md | PENDING |
| G | Tests (logit_consensus, policy_dispatch, self_residual_mixing) | PENDING |
| H | Documentation updates | PENDING |

## Agent Assignments

- **logit-consensus-agent**: Tasks B (logit-preserving policies) + H (docs update)
- **residual-mixing-agent**: Task C (self-residual alpha integration)
- **experiment-agent**: Tasks D+E (config + execution)
- **analysis-agent**: Task F (analysis + results)
- **tests-agent**: Task G (tests)

## Phase 2.13 Key Design

### New Consensus Policies (Task B)

1. **logit_average** — simple average of accumulated logits (not labels)
2. **confidence_weighted_logits** — per-sample confidence-weighted logit average
3. **reliability_weighted_logits** — node-level F1-weighted logit average
4. **margin_weighted_logits** (optional) — prediction margin-gated weighting

### Self-Residual Alpha Sweep (Task C)

alpha ∈ {0.1, 0.25, 0.5, 0.75, 1.0}

Formula: `update = (1 - alpha) * self_logits + alpha * neighbor_aggregate`

- alpha=1.0 → naive averaging (neighbor only, no self)
- alpha=0.0 → R=0 behavior (self only)
- alpha=0.25, 0.5, 0.75 → intermediate mixing

### Experiment Matrix (Task D/E)

- Models: MLP, DS-CNN
- Representations: label_only, full_logits (key comparison: label vs logit consensus)
- Topologies: line, ring, full
- Rounds: 0, 1, 2, 4
- Consensus policies: naive_average, logit_average, self_residual_average (alpha sweep)
- limit_train=2048, limit_test=1024, epochs=5

### Key Experiment Comparison

| Configuration | What it tests |
|---------------|---------------|
| DS-CNN, label_only, R>0 | Label consensus (Phase 2.12b baseline) |
| DS-CNN, full_logits, R>0, logit_average | Logit-preserving (NEW) |
| DS-CNN, full_logits, R>0, self_residual | Self-residual mixing (NEW) |
| MLP, full_logits, R>0, self_residual | MLP with self-residual (compare to DS-CNN) |

### Acceptance Criteria

1. All Phase 2.12b findings remain valid (label consensus degrades DS-CNN)
2. logit_average consensus does NOT degrade vs R=0 for both MLP and DS-CNN
3. self_residual with optimal alpha maintains R=0 performance
4. MLP and DS-CNN show different communication patterns (MLP benefits more)
5. 15+ tests pass
6. compileall clean
7. Results documented in phase2_13_results.md

## Progress Log

### 2026-04-28

- [ ] Task A: Fix Phase 2.12b conclusion boundary
- [ ] Task B: Implement logit-preserving consensus
- [ ] Task C: Integrate self-residual alpha sweep
- [ ] Task D: Create phase2_13_config
- [ ] Task E: Dry-run + execute
- [ ] Task F: Analysis + phase2_13_results.md
- [ ] Task G: Tests
- [ ] Task H: Documentation updates
