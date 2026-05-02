# Phase 4.4-v3 Schema Search Audit

**Date:** 2026-05-02
**Phase:** 4.4-v3 — Role-Aware Scheduler Characterization
**Agent:** schema-search-agent

---

## 1. Scheduler Schema v3 Coverage

### 1.1 Dimension Coverage

| Dimension | Fields | Status |
|-----------|--------|--------|
| role | `role_id`, `role_type` | ✅ Implemented in `role_aware_profile_schema.py` (lines 54-55) |
| runtime | `runtime_type` (TFLM+ESP-NN, ESP-DL+ESP-PPQ) | ✅ Supported in `runtime_characterization_v3.py` (line 89: SUPPORTED_RUNTIMES) |
| memory | `arena_peak_bytes`, `arena_request_bytes`, `flash_read_bytes` | ✅ Implemented in `role_aware_profile_schema.py` (lines 59-60) and `peak_memory_analyzer_v3.py` (line 47) |
| communication | `role_metadata_overhead`, `role_switch_overhead_us` | ✅ Documented in `phase4_4_v3_scheduler_characterization.md` (Section 5.1) |
| energy | (optional, deferred) | ❌ Not implemented |

### 1.2 Profile Table Operations

| Operation | Status | Location |
|-----------|--------|----------|
| `append_profile()` | ✅ | `role_aware_profile_schema.py:131` — Appends row to CSV with serialization |
| `load_profiles()` | ✅ | `role_aware_profile_schema.py:164` — Deserializes CSV rows to dicts |
| `save_profiles()` | ⚠️ | Not a standalone function; CSV append is used via `append_profile()` |
| `validate_profile()` | ✅ | `role_aware_profile_schema.py:190` — Validates required fields and role_type |

### 1.3 CSV Template Alignment

The template at `docs/planning/templates/role_aware_profile_schema.csv` contains all Phase 4.4-v3 fields:
- Phase 4.3 base fields (26 fields)
- Phase 4.4-v3 role-aware fields (9 fields: `role_id`, `role_type`, `backbone_inference_us`, `role_head_inference_us`, `total_inference_us`, `arena_peak_bytes`, `flash_read_bytes`, `role_switch_overhead_us`, `flash_model_load_us`)

---

## 2. Peak Memory Analyzer v3

### 2.1 Batch Mode Support

**Yes.** The `PeakMemoryAnalyzer` class provides `analyze_candidates()` (line 132) for batch processing of multiple `.tflite` model files.

### 2.2 Report Output

| Format | Method | Location |
|--------|--------|----------|
| JSON | `generate_json_report()` | `peak_memory_analyzer_v3.py:165` |
| CSV | `generate_csv_report()` | `peak_memory_analyzer_v3.py:189` |
| Both | `generate_reports()` | `peak_memory_analyzer_v3.py:201` — generates `_report.json` and `_report.csv` |

### 2.3 Integration with TFLite Memory Analyzer

**Yes.** `PeakMemoryAnalyzer` imports `TFLiteModelInfo` from `swarm_sense/analysis/tflite_memory_analyzer.py` (line 33) and uses it for:
- `TFLiteModelInfo.from_file()` for model parsing
- `estimate_tflm_arena_requirements()` for arena estimation
- `would_fit_in_esp32s3_dram()` for DRAM fit check

### 2.4 Risk Scoring Formula

From `risk_scorer.py`:

| Risk Level | Score | Threshold | Label |
|-----------|-------|-----------|-------|
| SAFE | 0 | arena < 200 KB | "safe" |
| WARNING | 1 | 200 KB <= arena < 270 KB | "warning" |
| CRITICAL | 2 | arena >= 270 KB | "critical" |

Thresholds in bytes:
- `THRESHOLD_SAFE = 200 * 1024` (200 KB)
- `THRESHOLD_WARNING = 270 * 1024` (270 KB)
- DRAM capacity default: 284 KB (ESP32-S3)

The `MemoryRiskScorer.score()` method returns a `RiskScore` dataclass with `score`, `label`, `arena_bytes`, `dram_capacity`, and `safe_margin_bytes`.

---

## 3. NAS / Search Pipeline

### 3.1 Staged Search Stages

#### Stage 1: Static Graph Prefilter
**Rejects candidates with:**
- Invalid `head_type` (must be `cnn1d`, `dscnn`, or `identity`)
- Non-positive `head_channels`
- Invalid `backbone_depth` (< 1)

**Function:** `staged_search.py:83` — `stage1_prefilter()`

#### Stage 2: Surrogate Cost Model
**Estimates:**
- Parameter count via `estimate_role_head_params()`
- Flash size via `estimate_flash_size()`
- Memory fit via `MemoryBudget.check_fit()`

**Keeps:** Top K candidates sorted by memory efficiency (default K=100)

**Function:** `staged_search.py:139` — `stage2_surrogate()`

#### Stage 3: Server-Side Training
**Trains:** Top K candidates from Stage 2 (default K=20)

**Augments with:** `accuracy`, `f1_score` objectives

**Fallback:** If no training function provided, uses surrogate accuracy based on model complexity

**Function:** `staged_search.py:201` — `stage3_server_train()`

#### Stage 4: Board Calibration
**Measures on real ESP32-S3 hardware:**
- Real latency (ms)
- Memory usage (KB)
- Measured accuracy

**Fallback:** If no calibration function provided, uses surrogate latency based on model size

**Function:** `staged_search.py:262` — `stage4_board_calibrate()`

#### Stage 5: Pareto Selection
**Objectives:**
- `accuracy` (maximize)
- `memory_kb` (minimize)
- `latency_ms` (minimize)
- `flash_kb` (minimize)

**Function:** `staged_search.py:323` — `stage5_pareto()`

### 3.2 Memory Budget Constraints

From `memory_budget.py`:

| Constraint | Value | Source |
|-----------|-------|---------|
| Internal DRAM | 284 KB | `ESP32S3_DRAM = 284 * 1024` |
| Flash Model Size | 1 MB | `ESP32S3_FLASH_MODEL_MAX = 1 * 1024 * 1024` |
| PSRAM | 0 KB | `ESP32S3_PSRAM = 0` (not available in current config) |

**Note:** `MemoryBudget.relaxed()` provides server-side exploration limits (8 GB DRAM, 10 GB Flash) for Stages 2-3.

---

## 4. Executability for Next Round

### 4.1 Tool-by-Tool Analysis

| Tool | Server-Only | Hardware Needed | Notes |
|------|-------------|-----------------|-------|
| `risk_scorer.py` | **YES** | No | Pure Python, no TensorFlow or hardware. Scores arena requests against DRAM capacity. |
| `peak_memory_analyzer_v3` | **PARTIAL** | TensorFlow needed for `.tflite` parsing | Uses `TFLiteModelInfo` which requires TensorFlow. Without `.tflite` files, cannot analyze candidates. |
| `staged_search` | **PARTIAL** | Stage 4 needs ESP32-S3 | Stages 1-2 fully server-executable. Stage 3 needs training function. Stage 4 needs `calibrate_fn` with real hardware. |
| `pareto_selector` | **YES** | No | Pure Python + numpy. No hardware or TensorFlow dependency. |

### 4.2 Stage Blocker Analysis

| Stage | Blocker | Can Proceed Without? |
|-------|---------|---------------------|
| Stage 1 | None | Full execution |
| Stage 2 | None | Full execution (surrogate model) |
| Stage 3 | Training function | Falls back to surrogate accuracy |
| Stage 4 | Board calibration function | Falls back to surrogate latency |
| Stage 5 | None | Full execution |

---

## 5. Key Finding

### 5.1 Functional Status

The Phase 4.4-v3 search tools are:

1. **Fully functional for INT8 candidate prefiltering on server:** YES
   - Stages 1-2 execute entirely on server
   - `risk_scorer.py` and `pareto_selector.py` are server-only
   - Batch memory analysis via `peak_memory_analyzer_v3` works with `.tflite` files

2. **Require board for some stages:** YES
   - Stage 4 (board calibration) needs real ESP32-S3 hardware for actual measurements
   - Stage 3 can proceed with surrogate accuracy fallback

3. **Mostly skeleton:** NO
   - All core functions are implemented with working logic
   - Surrogate models provide reasonable fallbacks for missing hardware
   - Pareto frontier computation is fully implemented

### 5.2 Search Space Size

The role head search space in `role_head_search.py` has **9 candidates**:
- `head_type`: 3 options (`cnn1d`, `dscnn`, `identity`)
- `head_channels`: 3 options (`8`, `16`, `32`)

The backbone is **fixed** (not searched) in Phase 4.4-v3.

### 5.3 CSV Template Verification

The template `docs/planning/templates/role_aware_profile_schema.csv` is aligned with the schema definition in `role_aware_profile_schema.py` (35 total fields: 26 Phase 4.3 + 9 Phase 4.4-v3 role-aware fields).

The batch schema template `docs/planning/templates/peak_memory_batch_schema.csv` contains peak memory analysis fields:
- `model_name`, `role_id`, `arena_request_bytes`, `peak_tensor_bytes`, `risk_score`, `risk_label`, `safe_margin_bytes`, `fits_esp32s3`, `file_size_bytes`, `suggested_opts`

---

## 6. Summary Table

| Component | Status | Notes |
|-----------|--------|-------|
| Role-aware schema (35 fields) | ✅ Complete | All dimensions implemented except energy (deferred) |
| Profile CRUD operations | ✅ Complete | `append_profile()`, `load_profiles()`, `validate_profile()` implemented |
| Peak Memory Analyzer v3 | ✅ Complete | Batch mode, JSON/CSV output, TFLite integration |
| Risk scoring (safe/warning/critical) | ✅ Complete | Thresholds: 200 KB / 270 KB on 284 KB DRAM |
| Staged Search (5 stages) | ✅ Complete | Fallback surrogates for missing hardware |
| Pareto Selection | ✅ Complete | Multi-objective: accuracy, memory_kb, latency_ms, flash_kb |
| Memory Budget Constraints | ✅ Complete | ESP32-S3: 284 KB DRAM, 1 MB Flash, 0 KB PSRAM |
| Search Space (9 candidates) | ✅ Complete | 3 head_type × 3 head_channels |

---

*Document created by schema-search-agent for Phase 4.4-v3b*
