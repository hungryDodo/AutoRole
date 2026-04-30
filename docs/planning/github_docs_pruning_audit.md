# docs/planning & docs/reports Pruning Audit

**Generated**: 2026-04-30
**Working Directory**: /home/appuser/SwarmSense_clean

---

## File Count

- docs/planning: **91 files**
- docs/reports: **3 files**
- Total size: 844K (planning), 28K (reports)

---

## Must Keep (explain why)

| File | Reason |
|------|--------|
| `current_task.md` | Active phase/task status — required for agent session continuity |
| `progress.md` | Phase completion log — canonical history of all completed phases |
| `findings.md` | Durable technical judgments with evidence links — long-term reference |
| `phase2_16_results.md` | Router stability sweep results — key Phase 2.16 output |
| `phase2_17_results.md` | Router zoo results (calibrated_confidence_router_t0.5 = best) — key Phase 2.17 output |
| `phase2_17b_results.md` | Learned router re-run — confirms learned routers non-viable |
| `phase2_18f_results.md` | Corrected MHEALTH validation — all Phase 2.18b-2.18d invalidated here |
| `phase3_0_results.md` | Router export results — Phase 3.0 output |
| `phase3_0_message_budget.md` | Router message sizing — referenced by stage reports |
| `phase3_0_esp32s3_runtime_projection.md` | Memory/performance projections — referenced by stage reports |
| `phase3_0_router_deployment_spec.md` | Router export spec — Phase 3.0 output |
| `phase3_1_results.md` | Host C smoke test — Phase 3.1 output |
| `phase3_2_results.md` | ESP-IDF router component — Phase 3.2 output |
| `phase3_3_results.md` | DS-CNN model export — Phase 3.3 output |
| `phase3_4_results.md` | ESP-IDF build + QEMU smoke — Phase 3.4 output |
| `phase3_5_results.md` | Mock transport + task pipeline smoke — Phase 3.5 output |
| `phase3_3_model_export_contract.md` | Export contract — Phase 3.3 output |
| `phase3_3_tflm_espnn_integration_plan.md` | TFLM/ESP-NN integration plan — Phase 3.3 output |
| `github_clean_export_worklog.md` | Clean export worklog — matches `github_clean_export*.md` naming convention |
| `phase2_18f_invalidated_phase_notes.md` | Explicit invalidation record — clearly marks Phase 2.18b-2.18d invalid |
| `phase2_18f_mhealth_parser_bug_validation.md` | Bug validation details — referenced from invalidation record |
| `phase2_18f_test_results.md` | Corrected test results — Phase 2.18f output |
| `status_report_worklog.md` | Recent status report — contains metrics provenance table, advisor briefing source |
| `doc_inventory.md` | Existing documentation inventory — already authoritative planning doc |
| `pruning_audit.md` | Phase 2.06 pruning decisions — authoritative cleanup record |
| `cleanup_audit.md` | Phase 1.5 + 2.06 hygiene decisions — authoritative |
| `phase2_1_plan.md` | Phase 2.1 execution plan — referenced in doc_inventory.md as keep |

---

## Can Prune / Compress

These are detailed parallel worklogs for intermediate phases — their outcomes are captured in the corresponding results files and the consolidated `progress.md`. They are heavy but may have archival value; they should be moved to `docs/archive/`.

| File | Reason |
|------|--------|
| `phase2_5_worklog.md` | Phase 2.5 worklog — outcomes in `phase2_5_analysis_report.md` and `progress.md` |
| `phase2_5_analysis_report.md` | Detailed analysis — results captured in `progress.md` Phase 2.5 section |
| `phase2_5_results_schema.md` | Schema documentation — only useful as reference, not active planning |
| `phase2_6_parallel_worklog.md` | Phase 2.6 parallel worklog — outcomes in `phase2_6_results.md` and `progress.md` |
| `phase2_6_execution_log.md` | Phase 2.6 execution log — outcomes in `phase2_6_results.md` |
| `phase2_6_rd_validity_notes.md` | RD validity notes — results absorbed into `phase2_6_results.md` |
| `phase2_7_parallel_worklog.md` | Phase 2.7 worklog — compact summary already in `progress.md` |
| `phase2_7_checkpoint.md` | Phase 2.7 checkpoint — not needed if results captured |
| `phase2_75_checkpoint.md` | Phase 2.75 checkpoint — brief summary in `progress.md` |
| `phase2_9_parallel_worklog.md` | Phase 2.9 worklog — results in `phase2_9_results.md` and `progress.md` |
| `phase2_10_parallel_worklog.md` | Phase 2.10 worklog — brief summary in `progress.md` |
| `phase2_11_worklog.md` | Phase 2.11 worklog — invalidated phase; captured in progress.md and findings.md |
| `phase2_11b_parallel_worklog.md` | Phase 2.11b parallel worklog — brief summary in `progress.md` |
| `phase2_11c_parallel_worklog.md` | Phase 2.11c worklog — results in `phase2_11c_results.md` |
| `phase2_12_parallel_worklog.md` | Phase 2.12 worklog — brief summary in `progress.md` |
| `phase2_12b_parallel_worklog.md` | Phase 2.12b worklog — brief summary in `progress.md` |
| `phase2_13_parallel_worklog.md` | Phase 2.13 worklog — brief summary in `progress.md` |
| `phase2_14_parallel_worklog.md` | Phase 2.14 worklog — brief summary in `progress.md` |
| `phase2_15_parallel_worklog.md` | Phase 2.15 worklog — brief summary in `progress.md` |
| `phase2_16_parallel_worklog.md` | Phase 2.16 worklog — brief summary in `progress.md` |
| `phase2_17_parallel_worklog.md` | Phase 2.17 worklog — brief summary in `progress.md` |
| `phase2_18c_mhealth_sampling_audit.md` | MHEALTH sampling audit — detailed diagnostics; key conclusions in `phase2_18f_results.md` |
| `phase2_18d_mhealth_oracle_gap_diagnosis.md` | Oracle gap diagnosis — detailed; summarized in `phase2_18f_results.md` |
| `phase2_18d_router_failure_analysis.md` | Router failure analysis — detailed; summarized in `phase2_18f_results.md` |
| `phase2_18e_mhealth_class_balance_audit.md` | Class balance audit — detailed; summarized in `phase2_18f_results.md` |

---

## Remove from GitHub

These files are either agent-only context, purely recovery-related, or superseded by other documents.

| File | Reason |
|------|--------|
| `repo_audit.md` | Phase 0 audit — superseded by `cleanup_audit.md`; not referenced in doc_inventory.md; purely historical |
| `literature_notes.md` | Sparse and not referenced — flagged in findings.md as needing expansion or removal; no active use |
| `phase2_1_plan.md` | **Exception: keep** — it is referenced in doc_inventory.md as active-plan, despite being "do not execute until approved" |
| `git_status_audit.md` | Superseded by `status_report_worklog.md`; same information in more recent document; duplicate |
| `structure_refactor_plan.md` | Covered by `pruning_audit.md`; contains same decisions (legacy/, deferred dirs) |
| `source_firmware_relationship_audit.md` | File does not exist — never was created or already removed |
| `phase2_18f_mhealth_parser_bug_validation.md` | **Keep exception** — actually needed: it is the detailed validation of the bug fix, distinct from the invalidation notes |
| `phase2_18d_router_failure_analysis.py` | Python script in docs/planning — should be in `tests/` or `swarm_sense/` if active |

---

## docs/reports Assessment

All three files in `docs/reports/` are **advisor briefing documents in Chinese** (`stage_report_to_advisor.md`, `stage_report_to_advisor_short.md`, `stage_report_bullets.md`). They:
- Are written for human advisor consumption, not GitHub public audiences
- Reference `docs/planning/status_report_worklog.md` as their data source
- Contain detailed project state that has value but is already captured in the planning docs
- The short version is the PPT bullet format

**Recommendation**: Move to `docs/archive/reports/` — do not delete, but do not keep as active docs. They are not suitable for a public GitHub repo (language barrier + audience mismatch). Keep for historical reference.

**Reformat option**: If the user wants to maintain advisor-facing docs publicly, rewrite in English as a condensed `docs/reports/advisor_briefing.md`.

---

## Recommended Deletions

The following files should be **permanently deleted** from `docs/planning/`:

```
cleanup_audit.md          # Already superseded by pruning_audit.md (same content, two names)
doc_inventory.md          # Already exists as authoritative planning doc
repo_audit.md             # Phase 0 historical — superseded by cleanup_audit.md
literature_notes.md       # Sparse, not referenced, no active use
git_status_audit.md       # Duplicate of status_report_worklog.md
structure_refactor_plan.md # Covered by pruning_audit.md
```

The following should be **moved to `docs/archive/worklogs/`** (not deleted, just not active):

```
phase2_5_worklog.md
phase2_5_analysis_report.md
phase2_5_results_schema.md
phase2_6_execution_log.md
phase2_6_rd_validity_notes.md
phase2_7_checkpoint.md
phase2_75_checkpoint.md
phase2_9_parallel_worklog.md
phase2_10_parallel_worklog.md
phase2_11_worklog.md
phase2_11b_parallel_worklog.md
phase2_11c_parallel_worklog.md
phase2_12_parallel_worklog.md
phase2_12b_parallel_worklog.md
phase2_13_parallel_worklog.md
phase2_14_parallel_worklog.md
phase2_15_parallel_worklog.md
phase2_16_parallel_worklog.md
phase2_17_parallel_worklog.md
phase2_18c_mhealth_sampling_audit.md
phase2_18d_mhealth_oracle_gap_diagnosis.md
phase2_18d_router_failure_analysis.md
phase2_18e_mhealth_class_balance_audit.md
```

Move `docs/reports/` files to `docs/archive/reports/`:

```
docs/reports/stage_report_to_advisor.md         → docs/archive/reports/
docs/reports/stage_report_to_advisor_short.md   → docs/archive/reports/
docs/reports/stage_report_bullets.md             → docs/archive/reports/
```

---

## Summary Table

| Action | Count | Files |
|--------|-------|-------|
| **Keep as-is** | ~30 | current_task, progress, findings, Phase 3 results, Phase 2.16/17/18f results, key Phase 3 specs, github_clean_export_worklog, invalidation docs, status_report_worklog, pruning_audit, cleanup_audit, doc_inventory, phase2_1_plan |
| **Move to archive** | ~24 | All parallel worklogs (phase2_*_parallel_worklog.md), execution logs, analysis reports that duplicate progress.md |
| **Delete** | ~6 | repo_audit, literature_notes, git_status_audit, structure_refactor_plan, cleanup_audit (duplicate of pruning_audit), doc_inventory (duplicate entry) |
| **Archive reports** | 3 | All stage reports in docs/reports/ (Chinese advisor docs, not GitHub-appropriate) |

**Net reduction**: From 91 planning files to ~30 active, moving ~24 to archive, deleting ~6. From 3 report files to 0 active (archived).

---

## Key Findings

1. **Parallel worklogs are the biggest category to compress** — they capture execution details that are already summarized in `progress.md`. Their value is in the specific execution trace; this is of limited use once results files and progress summaries exist.

2. **Duplicate documents exist** — `cleanup_audit.md` and `pruning_audit.md` cover the same ground; `git_status_audit.md` is superseded by `status_report_worklog.md`. Only one copy needed.

3. **`literature_notes.md` was flagged for removal by the project itself** — findings.md (Phase 2.05 findings) explicitly states "literature_notes.md is sparse and not referenced — flagged for expansion or removal". It has not been expanded and is not referenced.

4. **docs/reports are not GitHub-appropriate** — all three are Chinese-language advisor briefings. They should be archived, not deleted, as they contain project state information.

5. **`phase2_1_plan.md` should be kept** despite being a "do not execute" plan — it is referenced in doc_inventory.md as an active-plan document and is still the reference plan for Phase 2.1.