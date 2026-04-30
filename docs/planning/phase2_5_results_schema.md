# Phase 2.5 Results Schema Audit

## 1. Phase 2.4 batch_summary.json Schema

**File**: `/tmp/swarm_sense_artifacts/phase2_4_uci_small/batch_summary.json`

### Top-Level Fields
| Field | Type | Description | Example |
|-------|------|-------------|---------|
| `config` | string | Path to experiment config | `"swarm_sense/experiments/configs/phase2_4_sweep.yaml"` |
| `dataset` | string | Path to dataset | `"/tmp/uci_har_phase2_4/uci_har_windowed.npz"` |
| `models` | list[string] | List of model architectures | `["mlp", "cnn1d", "dscnn"]` |
| `representations` | list[string] | List of representations tested | `["label_only", "topk_logits", "full_logits", "embedding"]` |
| `epochs` | int | Training epochs | `5` |
| `seed` | int | Random seed | `42` |
| `total_runs` | int | Total number of runs | `12` |
| `successful` | int | Successful runs | `12` |
| `failed` | int | Failed runs | `0` |
| `elapsed_seconds` | float | Total elapsed time | `25.952267` |
| `runs` | list[dict] | Per-run details (see below) | — |

### runs[] Element Fields
| Field | Type | Description | Example |
|-------|------|-------------|---------|
| `model` | string | Model architecture | `"mlp"` |
| `representation` | string | Representation type | `"label_only"` |
| `status` | string | Run status | `"success"` |
| `cmd` | string | Full command executed | (long string) |
| `out_dir` | string | Output directory | `"/tmp/swarm_sense_artifacts/..."` |
| `stdout` | string | Captured stdout (JSON string) | `"{\n  \"model\": \"mlp\",..."` |

### Schema Issues
- `stdout` is a JSON string that contains nested results path but is not parsed
- No `num_params` field at top level (would be needed for Pareto plotting)

---

## 2. Phase 2.4 batch_summary.csv Schema

**File**: `/tmp/swarm_sense_artifacts/phase2_4_uci_small/batch_summary.csv`

### Fields
| Field | Type | Description | Example |
|-------|------|-------------|---------|
| `model` | string | Model architecture | `"mlp"` |
| `representation` | string | Representation type | `"label_only"` |
| `status` | string | Run status | `"success"` |
| `out_dir` | string | Output directory | `/tmp/swarm_sense_artifacts/...` |

### Schema Issues
- **Missing columns**: `config`, `dataset`, `models`, `representations`, `epochs`, `seed`, `total_runs`, `successful`, `failed`, `elapsed_seconds`
- The CSV is a stripped-down version of batch_summary.json, losing all experiment-level metadata
- No `num_params` field present

---

## 3. Phase 2.4 run results.csv (RD CSV) Schema

**File**: `/tmp/swarm_sense_artifacts/phase2_4_uci_small/run_001_mlp_label_only/results.csv`

### Single-Row CSV
| Field | Type | Description | Example |
|-------|------|-------------|---------|
| `representation` | string | Representation type | `"label_only"` |
| `top_k` | int | Top-k parameter | `1` |
| `estimated_bits_per_window` | float | Bit budget per window | `3.0` |
| `accuracy` | float | Test accuracy | `0.515625` |
| `macro_f1` | float | Macro F1 score | `0.4672529387441668` |

### RD run results.json Schema (for reference)

File: `run_001_mlp_label_only/results.json`

| Field | Type | Description | Example |
|-------|------|-------------|---------|
| `model` | string | Model name | `"mlp"` |
| `data` | string | Data path | — |
| `epochs` | int | Epochs | `5` |
| `num_params` | int | Model parameter count | `148358` |
| `test_samples` | int | Test samples | `512` |
| `representations` | list[string] | Representations list | — |
| `bits_tested` | list[int] | Bit budgets tested | `[]` |
| `top_k` | int | Top-k setting | `1` |
| `rows` | list[dict] | Per-representation rows | — |

### RD row Fields (inside rows[])
| Field | Type | Description | Example |
|-------|------|-------------|---------|
| `representation` | string | Rep type | `"label_only"` |
| `top_k` | int | Top-k | `1` |
| `estimated_bits_per_window` | float | Bits | `3.0` |
| `accuracy` | float | Accuracy | `0.515625` |
| `macro_f1` | float | Macro F1 | `0.4672...` |

### Schema Issues
- No `num_params` in the CSV output (only in results.json)
- No `fusion_f1` or `single_best_node_f1` (these are in multinode RD only)

---

## 4. Phase 2.4 metrics.json Schema (model_family output)

**File**: `/tmp/swarm_sense_artifacts/phase2_4_uci_small/run_003_mlp_full_logits/metrics.json`

### Fields
| Field | Type | Description | Example |
|-------|------|-------------|---------|
| `model` | string | Model architecture | `"mlp"` |
| `data` | string | Dataset path | `"/tmp/uci_har_phase2_4/uci_har_windowed.npz"` |
| `epochs` | int | Training epochs | `5` |
| `num_params` | int | Total model parameters | `148358` |
| `train_samples` | int | Training samples | `922` |
| `val_samples` | int | Validation samples | `102` |
| `test_samples` | int | Test samples | `512` |
| `in_channels` | int | Input channels | `9` |
| `window_size` | int | Window size | `128` |
| `num_classes` | int | Number of classes | `6` |
| `seed` | int | Random seed | `42` |
| `test_accuracy` | float | Test accuracy | `0.515625` |
| `test_macro_f1` | float | Test macro F1 | `0.4672529387441668` |

### Schema Issues
- This is a **single-model** output, not a multi-node RD result
- Contains `num_params` which is critical for Pareto analysis but this field is absent from RD results.csv
- No `estimated_bits_per_window` — this metric is in the RD results but not here
- The metrics.json and results.json schemas are inconsistent for the same run type

---

## 5. Phase 2.45 multinode_results.json Schema

**File**: `/tmp/swarm_sense_artifacts/phase2_45_multinode_rd/multinode_results.json`

### Top-Level Fields
| Field | Type | Description | Example |
|-------|------|-------------|---------|
| `model` | string | Model architecture | `"mlp"` |
| `data` | string | Data path | `"/tmp/uci_har_phase2_4/uci_har_windowed.npz"` |
| `epochs` | int | Epochs | `1` |
| `num_nodes` | int | Number of nodes | `3` |
| `representations` | list[string] | Representations tested | `["label_only", "topk_logits", "full_logits"]` |
| `bits_tested` | list[int] | Bit budgets tested | `[4, 8]` |
| `top_k` | int | Top-k parameter | `1` |
| `rows` | list[dict] | Per-representation results | — |

### rows[] Element Fields
| Field | Type | Description | Example |
|-------|------|-------------|---------|
| `representation` | string | Representation type | `"label_only"` |
| `num_nodes` | int | Number of nodes | `3` |
| `top_k` | int | Top-k setting | `1` |
| `single_best_node_f1` | float | F1 of best single node | `0.44770595630114524` |
| `fusion_f1` | float | F1 after fusion | `0.1945777016060061` |
| `fusion_method` | string | Fusion method | `"majority_vote"` |
| `estimated_bits_per_window` | float | Bit budget per window | `3.0` |

### Fusion Methods Observed
- `"majority_vote"` — for label_only
- `"topk_fusion"` — for topk_logits
- `"average_logits"` — for full_logits

---

## 6. Phase 2.45 multinode_results.csv Schema

**File**: `/tmp/swarm_sense_artifacts/phase2_45_multinode_rd/multinode_results.csv`

### Fields
| Field | Type | Description | Example |
|-------|------|-------------|---------|
| `representation` | string | Representation type | `"label_only"` |
| `num_nodes` | int | Number of nodes | `3` |
| `top_k` | int | Top-k parameter | `1` |
| `single_best_node_f1` | float | Best single node F1 | `0.44770595630114524` |
| `fusion_f1` | float | Fused F1 score | `0.1945777016060061` |
| `fusion_method` | string | Fusion method | `"majority_vote"` |
| `estimated_bits_per_window` | float | Bits per window | `3.0` |

### Schema Issues
- **Missing fields**: `model`, `epochs`, `data` (experiment-level metadata absent)
- **No `num_params`** — critical for Pareto plotting but not present

---

## 7. Unified Field Mapping Across Schemas

| Concept | batch_summary.json | batch_summary.csv | RD results.csv | RD results.json | metrics.json | multinode_results.json | multinode_results.csv |
|---------|-------------------|------------------|-----------------|-----------------|--------------|------------------------|----------------------|
| Model architecture | `runs[].model` | `model` | — | `model` | `model` | `model` | — |
| Representation | `runs[].representation` | `representation` | `representation` | `rows[].representation` | — | `rows[].representation` | `representation` |
| Status | `runs[].status` | `status` | — | — | — | — | — |
| Num params | — | — | — | `num_params` | `num_params` | — | — |
| Estimated bits | — | — | `estimated_bits_per_window` | `rows[].estimated_bits_per_window` | — | `rows[].estimated_bits_per_window` | `estimated_bits_per_window` |
| Accuracy | — | — | `accuracy` | `rows[].accuracy` | `test_accuracy` | — | — |
| Macro F1 | — | — | `macro_f1` | `rows[].macro_f1` | `test_macro_f1` | — | — |
| Single best node F1 | — | — | — | — | — | `rows[].single_best_node_f1` | `single_best_node_f1` |
| Fusion F1 | — | — | — | — | — | `rows[].fusion_f1` | `fusion_f1` |
| Fusion method | — | — | — | — | — | `rows[].fusion_method` | `fusion_method` |
| Num nodes | — | — | — | — | — | `rows[].num_nodes` / top-level `num_nodes` | `num_nodes` |
| Top-k | — | — | `top_k` | `top_k` | — | `rows[].top_k` | `top_k` |
| Epochs | `epochs` | — | — | `epochs` | `epochs` | `epochs` | — |
| Seed | `seed` | — | — | `seed` | `seed` | — | — |
| Output dir | `runs[].out_dir` | `out_dir` | — | — | — | — | — |

### Key Observations
1. **Unifiable fields**: `model`, `representation`, `estimated_bits_per_window`, `top_k` appear across multiple schemas
2. **Fusion metrics** (`fusion_f1`, `single_best_node_f1`) are ONLY in multinode results
3. **Single-node RD** uses `macro_f1` but multinode uses `fusion_f1` — naming inconsistency
4. **`num_params`** is only in `metrics.json` and `results.json`, NOT in CSV outputs or multinode results

---

## 8. Missing Fields for Pareto Plotting

Pareto analysis requires the following for F1 vs bits, F1 vs params plots:

### Fields Missing from ALL schemas
| Field | Needed For | Why |
|-------|-----------|-----|
| `num_params` | F1 vs params plot | Currently only in metrics.json and results.json, not in RD results.csv or multinode CSV |
| `model_family` | Grouping by architecture | Not tracked; would help distinguish mlp vs cnn1d vs dscnn |

### Fields Missing from Specific Outputs

**RD results.csv** is missing:
- `model` (only representation is present)
- `num_params` (critical for Pareto)

**multinode_results.csv** is missing:
- `model` (no experiment identifier)
- `epochs`
- `num_params`
- `data` (dataset path)

**metrics.json** is missing:
- `estimated_bits_per_window` (the core RD metric)
- `top_k` (unless encoded in representation name)

---

## 9. Phase 2.6 Result Schema Requirements

For full-dataset sweeps and pilot experiments, the unified schema must support:

### Required Fields for All Result Types

| Field | Type | Required For | Description |
|-------|------|-------------|-------------|
| `experiment_id` | string | All | Unique identifier for experiment |
| `phase` | string | All | Phase identifier (e.g., "phase2_6") |
| `model` | string | All | Model architecture (mlp, cnn1d, dscnn) |
| `num_params` | int | All | Total model parameters |
| `representation` | string | All | Representation type |
| `estimated_bits_per_window` | float | All | Bits transmitted per window |
| `top_k` | int | All | Top-k parameter |
| `fusion_f1` | float | Multi-node | Fused F1 score |
| `single_best_node_f1` | float | Multi-node | Best single node F1 |
| `fusion_method` | string | Multi-node | How nodes were fused |
| `num_nodes` | int | Multi-node | Number of nodes |
| `macro_f1` | float | Single-node | Single-node macro F1 |
| `accuracy` | float | All | Accuracy metric |
| `test_samples` | int | All | Test set size |
| `epochs` | int | All | Training epochs |
| `seed` | int | All | Random seed |
| `dataset` | string | All | Dataset path/identifier |
| `elapsed_seconds` | float | All | Runtime in seconds |
| `status` | string | All | Run status (success/failed) |

### Schema Consolidation Recommendations

1. **Consolidate single-node and multi-node schemas**: Both should use `f1` (not `fusion_f1` vs `macro_f1`)
2. **Add `num_params` to all outputs**: It is critical for Pareto analysis and must be in every CSV/JSON
3. **Add experiment-level metadata to CSV outputs**: batch_summary.csv lost `elapsed_seconds`, `seed`, `epochs`
4. **Standardize field names across phases**: 
   - Use `f1` instead of `macro_f1` or `fusion_f1`
   - Use `bits_per_window` instead of `estimated_bits_per_window`
5. **Add `model` to multinode CSV**: Currently only has `representation`
6. **Add `top_k` to metrics.json**: Currently absent but needed for full context

### CSV Schema for Phase 2.6 (Unified)
```
experiment_id,phase,model,num_params,representation,top_k,bits_per_window,f1,accuracy,num_nodes,fusion_method,single_best_f1,epochs,seed,status,elapsed_seconds
```

### JSON Schema Additions
```json
{
  "experiment_id": "pilot_mlp_label_only_run001",
  "phase": "phase2_6",
  "model": "mlp",
  "num_params": 148358,
  "representation": "label_only",
  "top_k": 1,
  "bits_per_window": 3.0,
  "f1": 0.4672,
  "accuracy": 0.5156,
  "num_nodes": 3,
  "fusion_method": "majority_vote",
  "single_best_f1": 0.4477,
  "fusion_f1": 0.1946,
  "epochs": 5,
  "seed": 42,
  "test_samples": 512,
  "dataset": "/tmp/uci_har_windowed.npz",
  "elapsed_seconds": 25.95,
  "status": "success"
}
```
