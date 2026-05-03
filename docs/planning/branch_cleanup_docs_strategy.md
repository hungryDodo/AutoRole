# Branch Cleanup Docs Strategy
# AutoRole Branch Reconciliation: docs/planning/* and README

**Date:** 2026-05-03
**Repo:** /home/appuser/AutoRole
**Remote:** git@github.com:hungryDodo/AutoRole.git
**Branches being merged:**
- `origin/phase4.7b-review-validation` (nightly tip, 23f8be4)
- `origin/nightly/phase4.7-autonomy` (identical to above)
- `origin/main` (baseline, 9fa1496)

---

## 1. current_task.md Conflict Resolution

### Canonical state after merge
- **Phase focus:** "Phase 4.7b review complete — direct accuracy measurement for board-proven model pending (Phase 4.8)"
- **Next action:** Phase 4.8 direct accuracy measurement

### Conflict analysis
Both `origin/main` and `origin/phase4.7b-review-validation` show `current_task.md` with Phase 4.6 as the latest marked complete. The branch adds Phase 4.7 status entries. There is no true content conflict — the branch simply has newer phase content that main lacks.

### Resolution
- **Take:** Branch version (`origin/phase4.7b-review-validation`)
- **Rationale:** Phase 4.7b is the most recent phase; it supersedes Phase 4.6 as the canonical current state
- **Preserve:** All Phase 4.4-v3 through Phase 4.6 entries (identical in both)
- **Add:** Phase 4.7 entries from branch (6 nightly cycles documented in branch)
- **Update phase focus line** to reflect Phase 4.7b completion

### Conflict summary
| Section | Main | Branch | Resolution |
|---------|------|--------|------------|
| Phase focus | "Phase 4.6 BOARD RESULTS RECONCILED" | "Phase 4.7 HAR accuracy validation pending" | Branch wins — later phase |
| Phase status list | Ends at Phase 4.6 | Adds Phase 4.7 entries | Branch wins — extend list |
| Phase 4.7 body | Missing | Present (nightly cycles 1-4) | Branch wins — add body |

---

## 2. progress.md Conflict Resolution

### Canonical state after merge
- Phase timeline reflects all completed phases through Phase 4.7b
- Final entry: Phase 4.7b outcome with board-proven latency figures
- Phase 4.8 listed as next step

### Conflict analysis
Both files show Phase 4.5 as "RECONCILE COMPLETE" and Phase 4.6 as "BOARD RESULTS RECONCILED". The branch adds Phase 4.7 progress entries and Phase 4.7b review findings. No conflicting content — only extension.

### Resolution
- **Take:** Branch version (more complete timeline)
- **Rationale:** Branch contains Phase 4.7 progress entries not in main
- **Preserve:** Phase 4.4-v3b through Phase 4.6 entries (identical)
- **Add:** Phase 4.7 nightly progress entries and Phase 4.7b final summary
- **Update current phase line** from "Phase 4.5 RECONCILE COMPLETE" to "Phase 4.7b REVIEW COMPLETE"

### Phase 4.7b key board results to preserve
From board-proven measurements (Phase 4.5/4.6, authoritative Windows source):
- CNN1D_SMALL_INT8: 38.6ms, 64KB (current latency baseline)
- dscnn_memsafe_tiny_stride4_int8: 85.9ms, 64KB (best DS-CNN latency)
- DS-CNN_V2_TINY_INT8: 340ms, 128KB (too slow — exceeds latency budget)
- Analyzer calibration: ~2.25x conservative (server predicted 288KB peak, actual 128KB sufficient)

### Accuracy caveat to preserve (Phase 4.7b)
- DSCNNBaseline proxy (stride2 first pool) achieved F1=0.9167 — but this is NOT the board-proven dscnn_memsafe_stride4_int8
- Board-proven dscnn_memsafe_tiny_stride4_int8 has stride4 at first DWConv — accuracy NOT yet directly measured
- DS-CNN accuracy advantage over CNN1D is PROXY only, +0.002pp, within noise

### Conflict summary
| Section | Main | Branch | Resolution |
|---------|------|--------|------------|
| Current phase | Phase 4.5 | Phase 4.5 | Identical |
| Phase 4.6 entry | Present | Present | Identical |
| Phase 4.7 entries | Missing | Present (6 cycles) | Branch wins — add |
| Phase 4.7b findings | Missing | Present | Branch wins — add |
| Current phase line | "Phase 4.5 RECONCILE COMPLETE" | "Phase 4.5 RECONCILE COMPLETE" | Update to Phase 4.7b |

---

## 3. findings.md Conflict Resolution

### Canonical state after merge
- Board results are canonical (from phase4.6-windows-memsafe-board and phase4.5-reconcile)
- Accuracy caveat clearly stated: proxy models do not directly prove board-proven model accuracy
- All experimental results preserved; invalidated results labeled as such
- Phase 4.7b review findings incorporated

### Conflict analysis
`findings.md` in main ends with Phase 4.4-v3b integration audit findings (2026-05-02). The branch version has additional Phase 4.7 findings and Phase 4.7b review conclusions. The branch's additions are newer and more complete.

The key Phase 4.7b accuracy finding (DSCNNBaseline F1=0.9167 was from stride2 proxy, NOT board-proven stride4 model) must be prominently preserved as it is a critical caveat for any accuracy claims.

### Resolution
- **Take:** Branch version (newer findings include Phase 4.7 and Phase 4.7b content)
- **Rationale:** Phase 4.7b review is the most recent authoritative finding; board-proven results from Phase 4.5/4.6 are the most credible hardware data
- **Preserve all existing findings** from Phase 4.0 through Phase 4.4-v3b (identical in both)
- **Add Phase 4.7 findings** from branch (accuracy pilot, NAS plan, literature update, memory-aware search)
- **Add Phase 4.7b review findings** with explicit accuracy caveat
- **Do NOT lose any experimental results** — invalidated phases (e.g., Phase 2.8) remain labeled as INVALIDATED

### Critical accuracy caveat
```
DSCNNBaseline (stride2 first pool) F1=0.9167 is NOT board-proven dscnn_memsafe_tiny_stride4_int8.
The stride4 architecture has NOT been directly accuracy-measured on board hardware.
Phase 4.8: direct accuracy measurement for board-proven model required.
```

### Conflict summary
| Section | Main | Branch | Resolution |
|---------|------|--------|------------|
| Phase 4.0-4.4-v3b findings | Present | Present | Keep (identical) |
| Phase 4.5-4.6 findings | Present (board-proven) | Present (board-proven) | Keep (authoritative) |
| Phase 4.7 findings | Missing | Present | Branch wins — add |
| Phase 4.7b findings | Missing | Present | Branch wins — add |
| Accuracy caveat | Absent | Present (critical) | Branch wins — add prominently |

---

## 4. README.md Conflict Resolution

### Canonical state after merge
- AutoRole v3 with board-proven results
- Phase summary updated to reflect Phase 4.7b completion
- Most complete version kept

### Conflict analysis
Both main and branch show the same README.md content (Phase 3.9b described as current). The branch may have additional Phase 4.7b content in `nightly_phase4_7_final_summary.md` and `nightly_phase4_7_worklog.md` but these do not directly modify README.md.

### Resolution
- **Take:** Branch version if it has Phase 4.7b content in README, otherwise main
- **Rationale:** README should reflect the most recent completed phase
- **If no substantive README change in branch:** keep main version, update phase line to "Phase 4.7b" if branch adds that
- **Note:** The task description references `/home/appuser/AutoRole` — verify README.md in that repo shows correct phase

### Conflict summary
| Section | Main | Branch | Resolution |
|---------|------|--------|------------|
| Phase description | Phase 3.9b | Same or Phase 4.7b | Take later phase |
| Results section | Pre-Phase 4.5 | Updated with board results | Take later version |

---

## 5. firmware/esp32s3_swarmsense/README.md Conflict Resolution

### Canonical state after merge
- Phase 4.0 Model Profiler Skeleton section present
- LED semantics from Phase 3.9 simplified palette
- PowerShell scripts documented

### Conflict analysis
`git diff origin/main origin/phase4.7b-review-validation -- firmware/esp32s3_swarmsense/README.md` produces no output — no differences between branches on this file.

### Resolution
- **Take:** Either (identical content)
- **Rationale:** No conflict exists between branches
- **Note:** File is already consistent across both branches

### Conflict summary
| Section | Main | Branch | Resolution |
|---------|------|--------|------------|
| Entire file | Identical | Identical | No action needed |

---

## 6. Branch-Specific Unique Documentation

The following files exist ONLY in `origin/phase4.7b-review-validation` (and `origin/nightly/phase4.7-autonomy`) and should be preserved during merge:

### Phase 4.7 Nightly Worklogs (do not overwrite, preserve)
- `docs/planning/nightly_phase4_7_worklog.md` — 6-cycle nightly progress log
- `docs/planning/nightly_phase4_7_final_summary.md` — final summary before review

### Phase 4.7b Review Documents (new, preserve all)
- `docs/planning/phase4_7b_branch_review.md` — branch review audit
- `docs/planning/phase4_7b_accuracy_validation_summary.md` — accuracy pilot results with caveat
- `docs/planning/phase4_7b_accuracy_validation_results.csv` — raw accuracy data
- `docs/planning/phase4_7b_pamap2_accuracy_audit.md` — PAMAP2 accuracy audit
- `docs/planning/phase4_7b_pareto_update.md` — Pareto frontier update
- `docs/planning/phase4_7b_firmware_consistency_review.md` — firmware consistency check
- `docs/planning/phase4_7b_merge_readiness.md` — merge readiness checklist
- `docs/planning/phase4_7b_nightly_artifact_review.md` — nightly artifact review
- `docs/planning/phase4_7b_test_health.md` — test health report

### Phase 4.7 Technical Documents (new, preserve all)
- `docs/planning/phase4_7_accuracy_pilot_results.md` — accuracy pilot results
- `docs/planning/phase4_7_accuracy_validation_plan.md` — validation plan
- `docs/planning/phase4_7_candidate_selection.md` — candidate model selection
- `docs/planning/phase4_7_espdl_parallel_route.md` — ESP-DL parallel feasibility
- `docs/planning/phase4_7_literature_update.md` — literature survey update
- `docs/planning/phase4_7_memory_aware_nas_next_plan.md` — NAS next steps

---

## 7. Merge Execution Order

1. **Checkout `origin/main`** as base
2. **Merge `origin/phase4.7b-review-validation`** (clean merge, no file-level conflicts expected on planning docs)
3. **Verify** `docs/planning/current_task.md` shows Phase 4.7b as current
4. **Verify** `docs/planning/progress.md` shows Phase 4.7b completion entry
5. **Verify** `docs/planning/findings.md` contains Phase 4.7b findings with accuracy caveat
6. **Verify** all Phase 4.7b-* files present in `docs/planning/`
7. **Update README.md phase line** if not already updated by merge

---

## 8. Rules Applied

1. **Never delete experimental results** — invalidated phases remain labeled INVALIDATED, not removed
2. **Board-proven results dominate proxy results** — Phase 4.5/4.6 board measurements are more credible than Phase 4.7b proxy accuracy
3. **Later phase wins for status** — Phase 4.7b supersedes Phase 4.6 as current phase
4. **Merge rather than overwrite** — when in doubt, keep both versions in merged form
5. **Accuracy caveat is load-bearing** — the DSCNNBaseline proxy caveat must not be lost or softened
6. **Branch-unique docs preserved** — all Phase 4.7b-* and nightly_phase4_7_* files must survive the merge