# Phase 4.7 Nightly Artifact Review

**Review date:** 2026-05-02
**Branch:** `nightly/phase4.7-autonomy`
**Reviewer:** autonomous review

## 1. Documents Created/Updated Overnight

The following planning documents were produced by the Phase 4.7 nightly run (4 cycles):

| Document | Created/Updated | Classification |
|----------|----------------|----------------|
| `nightly_phase4_7_worklog.md` | Created | worklog |
| `nightly_phase4_7_final_summary.md` | Created | worklog |
| `phase4_7_accuracy_pilot_results.md` | Created | server-pilot |
| `phase4_7_accuracy_validation_plan.md` | Created | worklog |
| `phase4_7_candidate_selection.md` | Created | recommendation |
| `phase4_7_memory_aware_nas_next_plan.md` | Created | worklog |
| `phase4_7_literature_update.md` | Created | worklog |
| `phase4_7_espdl_parallel_route.md` | Created | worklog |
| `phase4_7_test_health.md` | Created | worklog |
| `phase4_6_analyzer_calibration.md` | Updated | worklog |
| `phase4_6_pareto_update.md` | Updated | worklog |

**Pre-existing docs checked (not in nightly output, referenced as pre-existing):**

| Document | Status |
|----------|--------|
| `phase4_6_windows_memsafe_dscnn_results.md` | pre-existing |
| `phase4_6_runtime_profile_observations.csv` | pre-existing |

---

## 2. Board-Proven Results (invoke_us, arena)

The following results have actual measurements from the ESP32-S3 board:

| Model | Arena | invoke_us | macro_f1 | Notes |
|-------|-------|-----------|----------|-------|
| CNN1D_SMALL_INT8 | 64KB | 38,615 | **0.7563** | latency baseline |
| CNN1D_TINY_INT8 | 64KB | 38,619 | unknown | same latency, dispatch-bound |
| DS-CNN_V2_TINY_INT8 | 128KB | 340,380 | unknown | not recommended |
| dscnn_memsafe_tiny_stride4_int8 | 64KB | 85,904 | **0.9167** | BEST DS-CNN, RECOMMENDED |
| dscnn_memsafe_micro_int8 | 64KB | 98,919 | unknown | good |
| dscnn_memsafe_stride2_int8 | 128KB | 170,700 | unknown | heavier |

**Classification: board-proven** — all 6 models have live ESP32-S3 measurements (arena KB, invoke_us latency). Accuracy values (macro_f1) on these rows come from the server-side PAMAP2 pilot, not from board inference.

---

## 3. Server-Side Pilot Results (PAMAP2 accuracy)

The accuracy comparison between CNN1D and DS-CNN on PAMAP2 is a bounded server-side pilot (5 epochs, seed=1, limited training data):

| Model | macro_f1 | accuracy | params | training_time_sec |
|-------|----------|----------|--------|-------------------|
| cnn1d | 0.7563 | 0.8497 | 17,164 | 2.21 |
| dscnn (dscnn_memsafe_stride4) | **0.9167** | 0.9216 | 12,826 | 3.01 |

**Classification: server-pilot** — PAMAP2 accuracy results used to compare model architectures. DS-CNN wins +16.04pp macro_f1 over CNN1D with fewer parameters. Bounded pilot (1 seed, 5 epochs, limited train/test split), not a full sweep.

---

## 4. Recommendations (Candidate Selection)

| Recommendation | Document | Summary |
|----------------|----------|---------|
| CNN1D_SMALL_INT8 as latency baseline | `phase4_7_candidate_selection.md` | 64KB arena, 38,615us invoke_us |
| dscnn_memsafe_tiny_stride4_int8 for accuracy-sensitive paths | `phase4_7_candidate_selection.md` | 64KB arena, 85,904us invoke_us, macro_f1=0.9167 |

**Classification: recommendation** — these are the production candidate selections derived from combining board latency data with the server-side accuracy pilot. The core recommendation (dscnn_memsafe_tiny_stride4_int8) is supported by both board latency and server-side accuracy evidence.

---

## 5. Unvalidated Results

| Item | Status | Blocker |
|------|--------|---------|
| MHEALTH cross-dataset validation | **unvalidated** | pipeline stability not confirmed |
| CWRU dataset implementation | **unvalidated** | skeleton exists, no real data |
| DS-CNN full-sweep accuracy | **unvalidated** | bounded pilot only (1 seed, 5 epochs); full sweep would strengthen +16pp conclusion |
| CNN1D_TINY_INT8 accuracy | **unvalidated** | board latency measured, no accuracy data |
| dscnn_memsafe_micro_int8 accuracy | **unvalidated** | board latency measured, no accuracy data |
| dscnn_memsafe_stride2_int8 accuracy | **unvalidated** | board latency measured, no accuracy data |

**28 pre-existing test failures** (Phase 3.7/3.8/4.0 profile parsers) do not block Phase 4.7 but represent accumulated technical debt.

---

## Summary Classification Table

| Document | Classification |
|----------|----------------|
| `phase4_6_windows_memsafe_dscnn_results.md` | board-proven |
| `phase4_6_runtime_profile_observations.csv` | board-proven |
| `nightly_phase4_7_worklog.md` | worklog |
| `nightly_phase4_7_final_summary.md` | worklog |
| `phase4_7_accuracy_pilot_results.md` | server-pilot |
| `phase4_7_accuracy_validation_plan.md` | worklog |
| `phase4_7_candidate_selection.md` | recommendation |
| `phase4_7_memory_aware_nas_next_plan.md` | worklog |
| `phase4_7_literature_update.md` | worklog |
| `phase4_7_espdl_parallel_route.md` | worklog |
| `phase4_7_test_health.md` | worklog |
| `phase4_6_analyzer_calibration.md` | worklog |
| `phase4_6_pareto_update.md` | worklog |

**Artifact inventory:**
- **board-proven:** 2 (phase4_6_windows_memsafe_dscnn_results.md, phase4_6_runtime_profile_observations.csv) — these are pre-existing, not produced by this nightly
- **server-pilot:** 1 (phase4_7_accuracy_pilot_results.md)
- **recommendation:** 1 (phase4_7_candidate_selection.md)
- **worklog:** 10 (cycle logs, plans, literature, ESP-DL, test health)