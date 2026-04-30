# Phase 2.18d Results — MHEALTH Router Failure Diagnosis + Hygiene

**Date:** 2026-04-28
**Status:** PARTIAL (awaiting mhealth-oracle-gap-agent and router-failure-agent diagnosis)

## ⚠️ CRITICAL INVALIDATION

**This file is INVALIDATED.** All MHEALTH oracle gap diagnosis and router failure analysis in Phase 2.18d used garbage activity labels due to a parser bug (`activity_ids = data[:, 0]` instead of `data[:, -1]`). See `phase2_18_results.md` for details. Valid results begin at Phase 2.18e.

## Hygiene Fixes

- .gitignore: fixed datasets/ → /datasets/ and llms/ → /llms/ path patterns (lines 88-89)
- NOTE: 2 pre-existing test failures in test_mhealth_sampling.py (tests written expecting fixes not yet implemented in codebase)

## MHEALTH Oracle Gap Diagnosis

[Summary from mhealth-oracle-gap-agent — PENDING]

## Router Failure Analysis

[Summary from router-failure-agent — PENDING]

## PAMAP2 Conclusions — Generalization Assessment

Can PAMAP2 router conclusions generalize to MHEALTH?

| Conclusion | PAMAP2 | MHEALTH | Generalizes? |
|---|---|---|---|
| Oracle gap exists | ~3.3 pp | 25.9 pp | YES — but magnitude differs |
| Smart routers > no_comm | calibrated_conf_t0.5 +0.6pp | +0.14 pp | PARTIAL — weak on MHEALTH |
| calibrated_confidence best | YES | ~ ties no_comm | NO |
| margin_router ~ no_comm | -0.002 pp | +0.15 pp | PARTIAL |
| learned_linear collapses | YES | [TBD] | [TBD] |

## Root Cause Summary

Why do MHEALTH routers fail to exploit the oracle gap?

1. [root cause 1 — PENDING diagnosis]
2. [root cause 2 — PENDING diagnosis]
3. [root cause 3 — PENDING diagnosis]

## Next Steps Recommendation

Priority order:
1. [action] — [rationale]
2. [action] — [rationale]
3. [action] — [rationale]

## Verification

- [x] .gitignore fixed
- [x] compileall passed
- [ ] pytest 0 failed (2 pre-existing test failures in test_mhealth_sampling.py)
- [ ] oracle gap diagnosis written [PENDING]
- [ ] router failure analysis written [PENDING]
