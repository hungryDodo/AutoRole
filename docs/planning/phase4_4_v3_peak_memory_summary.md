# Phase 4.4-v3: Peak Memory Summary

**Date**: 2026/05/02
**Status**: Complete — Batch memory analysis with risk scoring

## 1. Overview

Phase 4.4-v3 extends Phase 4.3 peak memory analysis with:
- Batch analysis mode for multiple model candidates
- Risk scoring based on arena/DRAM ratio
- Automated report generation (JSON + CSV)
- PSRAM offload strategy documentation

## 2. Memory Characterization

### 2.1 ESP32-S3 Memory Map

| Region | Size | Purpose |
|--------|------|---------|
| Internal DRAM | 284 KB | Hot tensors, arena, active inference |
| PSRAM (external) | 8 MB | Cold weights, model constants, buffers |
| Flash | 4 MB | App code, model files |

### 2.2 Hot/Cold Memory Split

**Hot Memory (Internal DRAM)** — accessed every inference cycle:
- Input tensors
- Output tensors
- Peak activation tensors
- TFLM arena working memory
- Op temporary buffers

**Cold Memory (PSRAM)** — accessed infrequently:
- Model weight constants
- Lookup tables
- Calibration data
- Non-critical buffers

### 2.3 Memory Allocation Strategy

```
Hot (DRAM)                          Cold (PSRAM)
=========                           ============
Input tensors                       Model weights
Output tensors                      Constant tensors
Peak activations                   
TFLM arena                          Large buffers
Op temp buffers                     Lookup tables
```

## 3. Risk Scoring

Risk levels based on arena request vs DRAM capacity (284 KB):

| Risk | Level | Arena Range | Action |
|------|-------|-------------|--------|
| 0 | SAFE | < 200 KB | Ready for deployment |
| 1 | WARNING | 200-270 KB | Monitor closely |
| 2 | CRITICAL | >= 270 KB | Optimize or use PSRAM |

### 3.1 Risk Score Formula

```
risk_score = 0 if arena < 200KB
           = 1 if 200KB <= arena < 270KB
           = 2 if arena >= 270KB
```

### 3.2 Safe Margin Calculation

```
safe_margin = DRAM_capacity - arena_request
```

## 4. PSRAM Offload Strategy

### 4.1 When to Use PSRAM

| Scenario | Recommendation |
|----------|----------------|
| arena >= 270 KB | PSRAM offload required |
| 200 KB <= arena < 270 KB | PSRAM optional, monitor |
| arena < 200 KB | Internal DRAM sufficient |

### 4.2 Offload Procedure

1. Identify cold tensors (constants, weights)
2. Mark tensors for PSRAM allocation via `heap_caps_malloc`
3. Update TFLM arena configuration
4. Verify inference latency budget

### 4.3 PSRAM Configuration

```c
// Example PSRAM allocation
void *psram_buffer = heap_caps_malloc(size, MALLOC_CAP_SPIRAM);

// TFLM arena in PSRAM
tflm_ctx->arena = heap_caps_malloc(arena_size, MALLOC_CAP_SPIRAM);
```

## 5. Per-Role Memory Budgets

Based on Phase 4.3 analysis, recommended budgets per role:

| Role | Model Type | Est. Arena | Risk | Budget |
|------|------------|------------|------|--------|
| Sensor | CNN1D small | 24 KB | 0 (SAFE) | 32 KB |
| Sensor | CNN1D tiny | 24 KB | 0 (SAFE) | 32 KB |
| Router | DS-CNN v2 small | 296 KB | 2 (CRITICAL) | 0 KB* |
| Router | DS-CNN v2 tiny | 296 KB | 2 (CRITICAL) | 0 KB* |
| Aggregator | MLP small | 296 KB | 2 (CRITICAL) | 0 KB* |

*Requires INT8 quantization or PSRAM offload

## 6. Known Blocked Models

| Model | Peak Tensor | Arena Est. | DRAM Available | Status |
|-------|-------------|------------|----------------|--------|
| DS-CNN v2 small | 288 KB | 296 KB | 284 KB | BLOCKED |
| DS-CNN v2 tiny | 288 KB | 296 KB | 284 KB | BLOCKED |
| MLP small | 288 KB | 296 KB | 284 KB | BLOCKED |
| MLP tiny | 288 KB | 296 KB | 284 KB | BLOCKED |

## 7. Optimization Paths

| Optimization | Memory Reduction | Feasibility |
|-------------|-----------------|-------------|
| INT8 quantization | 75% | Requires regeneration |
| Layer reduction | 50-75% | Requires retraining |
| Weight pruning | 20-50% | Post-training |
| Input window reduction | Variable | Requires retraining |
| PSRAM offload | N/A | Code change only |

## 8. Tool Usage

### 8.1 Batch Analysis

```python
from swarm_sense.analysis.peak_memory_analyzer_v3 import PeakMemoryAnalyzer

analyzer = PeakMemoryAnalyzer()
df = analyzer.analyze_candidates([
    "models/cnn1d_small.tflite",
    "models/dscnn_v2_small.tflite",
])

# Generate reports
analyzer.generate_reports(df, output_dir="reports/")
```

### 8.2 Risk Scoring

```python
from swarm_sense.analysis.risk_scorer import MemoryRiskScorer

scorer = MemoryRiskScorer(dram_capacity=284000)
risk = scorer.score(arena_request=250000)
print(f"Risk: {risk.label} ({risk.score})")

# Get optimization suggestions
suggestions = scorer.suggest_optimizations(current_arena=250000)
```

### 8.3 CLI Usage

```bash
# Single model analysis
python -m swarm_sense.analysis.tflite_memory_analyzer model.tflite --json

# Batch JSON report
python -c "
from swarm_sense.analysis.tflite_memory_analyzer import analyze_batch, generate_batch_report
models = analyze_batch(['model1.tflite', 'model2.tflite'])
generate_batch_report(models, 'batch_report.json')
"
```

## 9. Output Schemas

### 9.1 JSON Report Schema

```json
{
  "summary": {
    "total_candidates": 10,
    "safe_count": 5,
    "warning_count": 3,
    "critical_count": 2,
    "fits_esp32s3_count": 5
  },
  "candidates": [
    {
      "model_path": "models/cnn1d_small.tflite",
      "model_name": "cnn1d_small",
      "role_id": "sensor",
      "arena_request_bytes": 25088,
      "peak_tensor_bytes": 16384,
      "risk_score": 0,
      "risk_label": "safe",
      "safe_margin_bytes": 258944,
      "fits_esp32s3": true,
      "file_size_bytes": 19584,
      "suggested_opts": ["int8_quantization", "layer_reduction"]
    }
  ]
}
```

### 9.2 CSV Schema

See `docs/planning/templates/peak_memory_batch_schema.csv`

## 10. Current Status

| Component | Status |
|-----------|--------|
| RiskScorer | Complete |
| PeakMemoryAnalyzer (batch) | Complete |
| JSON/CSV reports | Complete |
| Phase 4.3 integration | Complete |
| Tests | Complete |

## 11. References

- Phase 4.3 Peak Memory Summary: `docs/planning/phase4_3_peak_memory_summary.md`
- TFLite Memory Analyzer: `swarm_sense/analysis/tflite_memory_analyzer.py`
- Risk Scorer: `swarm_sense/analysis/risk_scorer.py`
- Batch Analyzer: `swarm_sense/analysis/peak_memory_analyzer_v3.py`
