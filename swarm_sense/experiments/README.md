# SwarmSense Experiments

**What this is**: Phase 2+ server-side profiling infrastructure.

**NOT responsible for**: Dataset pipeline (see `swarm_sense/datasets/`), model implementations (see `swarm_sense/models/`), or firmware (see `swarm_sense/firmware/`).

## Components

| Component | File | What it does |
|-----------|------|--------------|
| Data loader | `common/data_loader.py` | Loads Phase 1 NPZ output, provides train/val/test split |
| Node views | `common/node_views.py` | Splits multi-channel NPZ into per-node views (pseudo-node simulation) |
| Model family runner | `model_family/run.py` | Trains and evaluates MLP/CNN1D/DS-CNN on NPZ data |
| RD extractor | `representation_rate_distortion/extractor.py` | Representation extractors (label_only, full_logits, topk_logits, embedding, prototype_id, binary_code) |
| RD runner (single-node) | `representation_rate_distortion/run.py` | Single-node RD evaluation (tautological — see multi-node below) |
| RD runner (multi-node) | `representation_rate_distortion/multinode.py` | Multi-node RD evaluation with per-node training + fusion |
| Batch profiler | `profiling_batch/run.py` | Orchestrates sweep runs across (model, representation) matrix |
| Config templates | `configs/phase2_*.yaml` | YAML configs for batch runs |

## Usage

### Model Family

```bash
python -m experiments.model_family.run \
    --data <npz> --model mlp --epochs 1 --out <dir>
# Models: mlp, cnn1d, dscnn
# Output: <out>/metrics.json (accuracy, macro_f1, num_params)
```

### Rate-Distortion (single-node — tautological, use multi-node for real RD evaluation)

```bash
python -m experiments.representation_rate_distortion.run \
    --data <npz> --model mlp --epochs 1 \
    --representations label_only,topk_logits,full_logits \
    --bits 2,4,8 --top-k 2 --out <dir>
# Representations: label_only, full_logits, topk_logits, embedding, prototype_id, binary_code
# Output: <out>/results.csv + <out>/results.json
```

**Note**: Single-node RD evaluation recomputes argmax at evaluation time, making all representations produce identical accuracy. For genuine rate-distortion evaluation (representation affects fusion accuracy), use multi-node RD below.

### Multi-Node Rate-Distortion (correct RD evaluation)

```bash
python -m experiments.representation_rate_distortion.multinode \
    --config swarm_sense/experiments/configs/phase2_45_multinode_rd.yaml \
    --out /tmp/multinode_rd --dry-run   # verify first
python -m experiments.representation_rate_distortion.multinode \
    --config swarm_sense/experiments/configs/phase2_45_multinode_rd.yaml \
    --out /tmp/multinode_rd --execute
# Output: <out>/multinode_results.json with per-representation fusion_f1 and single_best_node_f1
```

**New in Phase 2.85+**: CLI arguments for preprocessing and training control:

| Argument | Values | Purpose |
|----------|--------|---------|
| `--normalize` | `zscore`, `none` | Apply train-only z-score normalization (recommended for PAMAP2) |
| `--split-mode` | `subject_disjoint`, `window_random` | Train/test split strategy |
| `--class-weight` | `none`, `balanced` | Class-balanced weighted CrossEntropyLoss |
| `--num-classes` | integer | Override auto-detected number of classes |

```bash
# Example: PAMAP2 with normalization + window_random split + class balancing
python -m experiments.representation_rate_distortion.multinode \
    --data /tmp/pamap2_windowed.npz \
    --model mlp --num-nodes 3 --epochs 5 \
    --representations label_only,topk_logits,full_logits \
    --bits 2,4,8,16 --top-k 1 \
    --out /tmp/phase2_9_mlp \
    --num-classes 8 --normalize zscore --split-mode window_random \
    --class-weight balanced --execute
```

Multi-node RD trains per-node models, extracts representations, fuses via majority_vote/average_logits/topk_fusion, and evaluates fusion accuracy. Representation choice genuinely affects fusion quality.

## Node View Layouts

The `split_into_node_views()` function supports two layouts:

| Layout | Dataset | Description |
|--------|---------|-------------|
| `uci_har_9ch` | UCI_HAR | 1 sensor, 9 channels, 3 pseudo-nodes (total_acc, body_acc, body_gyro) |
| `pamap2_3node` | PAMAP2 | 3 physical IMU sensors (hand/chest/ankle), 27 channels (9 per sensor) |

**uci_har_9ch** (default):
- Node 0: channels 0-2 (total_acc_x/y/z)
- Node 1: channels 3-5 (body_acc_x/y/z)
- Node 2: channels 6-8 (body_gyro_x/y/z)

**pamap2_3node** (true physical nodes):
- Node 0 (hand/wrist): columns 3-20 (18 IMU channels per sensor block)
- Node 1 (chest): columns 21-38 (18 IMU channels)
- Node 2 (ankle): columns 39-53 (18 IMU channels)

The dedicated `split_into_pamap2_node_views()` function is also available for explicit PAMAP2 splitting.

Note: PAMAP2 node view splitting uses 27 channels (9 per sensor). The `pamap2_3node` layout slices as `[:9], [9:18], [18:27]` giving 9 channels per node.

## Analysis CLI

The `pareto.py` analysis tool normalizes results across Phase 2.4 (single-node) and Phase 2.45 (multi-node) experiments and identifies pareto-optimal candidates.

```bash
# Normalize and combine batch_summary + multinode_results
python -m experiments.analysis.pareto \
    --inputs /tmp/phase2_4_out/batch_summary.csv /tmp/phase2_45_out/multinode_results.csv \
    --out /tmp/pareto_analysis

# Outputs (in --out directory):
#   normalized_results.csv    — unified schema across all input artifacts
#   best_by_macro_f1.csv      — best F1 per (model, representation) pair
#   pareto_frontier.csv       — non-dominated candidates (max F1, min bits)
#   analysis_report.md        — human-readable summary
```

**Plots** (generated if matplotlib available):
- `f1_vs_bits.png` — accuracy vs communication bits for all candidates
- `f1_vs_params.png` — accuracy vs model parameters
- `representation_comparison.png` — bar chart comparing representations
- `pareto_frontier.png` — scatter plot with pareto frontier highlighted

**Schema normalization**: Phase 2.4 batch_summary.csv has (model, representation, status, out_dir) with accuracy in sub-run JSON. Phase 2.45 multinode_results.csv has (representation, num_nodes, top_k, single_best_node_f1, fusion_f1, fusion_method, estimated_bits_per_window). The analysis CLI unifies these into normalized CSV with columns: source, model, representation, bits, single_node_f1, fusion_f1, fusion_method.

**Note**: Single-node results (Phase 2.4) are tautological — all representations produce identical accuracy per model. Multi-node results (Phase 2.45) are valid — representation choice affects fusion quality. Always label results by source.

## Output Format

- `model_family/run.py` → `<out>/metrics.json`
- `representation_rate_distortion/run.py` → `<out>/results.csv` (human-readable) + `<out>/results.json` (structured)
- `profiling_batch/run.py` → `<out>/batch_summary.csv` + `<out>/batch_summary.json`

## Batch Profiling Runner (Phase 2.1)

```bash
# 1. Generate synthetic NPZ (smoke test)
python -m swarm_sense.datasets.preprocess --dataset synthetic --out /tmp/syn_tiny

# 2. Dry run — verify config and planned runs
python -m swarm_sense.experiments.profiling_batch.run \
    --config swarm_sense/experiments/configs/phase2_1_tiny.yaml \
    --out /tmp/phase2_1_out --dry-run

# 3. Execute batch
python -m swarm_sense.experiments.profiling_batch.run \
    --config swarm_sense/experiments/configs/phase2_1_tiny.yaml \
    --out /tmp/phase2_1_out --execute
```

Config files:
- `configs/phase2_1_tiny.yaml` — tiny smoke run (1 epoch, 1 model)
- `configs/phase2_1_small.yaml` — UCI HAR full sweep (10 epochs, 3 models, 8 representations)
- `configs/phase2_2_real_smoke.yaml` — real data smoke with env var placeholders (SWARM_SENSE_UCI_HAR_PATH, SWARM_SENSE_WISDM_PATH)
- `configs/phase2_4_sweep.yaml` — small real-data sweep (mlp/cnn1d/dscnn × 4 representations)
- `configs/phase2_45_multinode_rd.yaml` — multi-node RD evaluation (3 pseudo-nodes, 3 representations, bit budget sweep)
- `configs/phase2_16_router_stability.yaml` — router stability grid sweep (24 runs: epochs × train × test × seeds)

## Real Dataset Preflight (Phase 2.2)

Before running real data through the pipeline, validate the local path:

```bash
python -m swarm_sense.datasets.preflight --dataset uci_har --input /path/to/UCI_HAR
python -m swarm_sense.datasets.preflight --dataset wisdm --input /path/to/WISDM
# With output report:
python -m swarm_sense.datasets.preflight --dataset uci_har --input /path/to/data --out /tmp/report.json
```

Preflight checks: path exists, layout recognizable, files present, can read samples, label map available. Outputs suggested preprocess command.

## Real Smoke Workflow (Phase 2.2)

```bash
# 1. Validate local path
python -m swarm_sense.datasets.preflight --dataset uci_har --input $SWARM_SENSE_UCI_HAR_PATH

# 2. Limited preprocess (avoids full-dataset processing for smoke)
python -m swarm_sense.datasets.preprocess --dataset uci_har \
    --input $SWARM_SENSE_UCI_HAR_PATH \
    --out /tmp/uci_smoke \
    --limit-train 50 --limit-test 20

# 3. Run real smoke batch
export SWARM_SENSE_UCI_HAR_PATH=/path/to/UCI_HAR_Dataset
python -m swarm_sense.experiments.profiling_batch.run \
    --config swarm_sense/experiments/configs/phase2_2_real_smoke.yaml \
    --out /tmp/phase2_2_out --dry-run   # verify first
python -m swarm_sense.experiments.profiling_batch.run \
    --config swarm_sense/experiments/configs/phase2_2_real_smoke.yaml \
    --out /tmp/phase2_2_out --execute
```

## Phase 2.9: PAMAP2 Corrected Pilot RD (2026-04-27)

Phase 2.8 results were invalidated due to critical bugs (missing `node_models.append`, no normalization, no NaN handling). Phase 2.9 re-executes with corrected configuration.

### Key Corrections from Phase 2.8

| Parameter | Phase 2.8 (broken) | Phase 2.9 (corrected) |
|-----------|---------------------|----------------------|
| `--normalize` | `none` | `zscore` |
| `--split-mode` | `subject_disjoint` | `window_random` |
| `--class-weight` | `none` | `balanced` |
| `node_models.append(model)` | MISSING (bug) | FIXED |

### Command

```bash
python -m swarm_sense.experiments.representation_rate_distortion.multinode \
  --data /tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz \
  --model mlp --num-nodes 3 --epochs 5 \
  --representations label_only,topk_logits,full_logits \
  --bits 2,4,8,16 --top-k 1 --out /tmp/phase2_9_mlp \
  --num-classes 8 --normalize zscore --split-mode window_random \
  --class-weight balanced --execute
```

### Expected Improvements

- `node_models.append(model)` fix: fusion now uses trained models instead of random initialization
- z-score normalization: PAMAP2 channel scales vary 100x — essential for MLP training
- window_random split: more training samples per class vs subject_disjoint with 2 subjects
- class_weight balanced: compensates for imbalanced activity distribution in PAMAP2

See `docs/planning/phase2_9_results.md` for full results.

## Phase 2.11: Communication Rounds Simulation (B/R Tradeoff)

**Goal**: Extend one-shot late fusion (R=0) to R-round gossip/consensus. Study how communication rounds R, topology, and representation type affect fusion F1.

### Configuration

```yaml
model: dscnn
epochs: 3
num_nodes: 3
representations: [label_only, topk_logits, full_logits]
rounds: [0, 1, 2, 4, 8]
topologies: [line, full]
normalize: zscore
split_mode: window_random
```

### Key Concepts

- **R=0**: Local-only baseline (no communication between nodes)
- **R=1**: One round of bidirectional edge exchange
- **R→large**: Information reaches R-hop neighbors; with full topology approaches centralized late fusion
- **Topologies**: line (N-1 edges/round), full (N(N-1)/2 edges/round)

### Execution

```bash
python -m swarm_sense.experiments.communication_rounds.run \
  --config swarm_sense/experiments/configs/phase2_11_comm_rounds.yaml \
  --out /tmp/phase2_11_comm_rounds --execute
```

### Output

- `results.csv` — 30 rows (3 reps × 2 topologies × 5 R values)
- `results.json` — structured summary with best_by_rounds, best_by_topology, pareto_candidates

### Known Anomaly (SUPERSEDED by Phase 2.11c)

**⚠️ ANOMALY FLAG**: All 30 rows show identical fusion_f1=0.87245 regardless of R, topology, or representation. This is suspicious and suggests the GossipSimulator consensus computation may be converging to the same result across all configurations. Investigation required before interpreting B/R tradeoff results. See `docs/planning/phase2_11_results.md`.

**Update (2026-04-27)**: Phase 2.11c re-executed with fixed GossipSimulator (3 bugs fixed in Phase 2.11b). All tests pass, valid B/R tradeoff data obtained. Phase 2.11 results are superseded. See `docs/planning/phase2_11c_results.md`.

### Gossip Protocol Components

| Component | File |
|-----------|------|
| Topology | `swarm_sense/protocols/gossip/topology.py` |
| Message schema | `swarm_sense/protocols/gossip/message.py` |
| Consensus rules | `swarm_sense/protocols/gossip/consensus.py` |
| Simulator | `swarm_sense/protocols/gossip/simulator.py` |

## Phase 2.13: Logit-Preserving Consensus + Self-Residual Mixing (2026-04-28)

**Goal**: Test if logit-preserving consensus (logit_average, self_residual_average) fixes the degradation seen with label-only consensus.

### Key Results

| Configuration | R=0 F1 | R>0 F1 | Delta |
|--------------|--------|--------|-------|
| label_only / any topology | 0.885 | 0.870 | -0.015 |
| full_logits / any topology | 0.884 | 0.871 | -0.013 |

**Conclusion**: Logit-preserving does NOT fix degradation. R=0 remains optimal.

### CORRECT Conclusion Framing

**Phase 2.13 proves: "unconditional consensus is harmful" — NOT "communication is useless".**

Root cause: Forced mixing destroys per-node specialist representations. This motivates selective communication.

## Phase 2.14: Selective Communication + Specialist Router (2026-04-28)

**Goal**: Selective communication policies that only fuse when nodes disagree or confidence is low.

### Routing Policies

| Policy | Description |
|--------|-------------|
| `no_comm` | R=0 baseline — local prediction only |
| `always_fuse` | Unconditional fusion (baseline) |
| `disagreement_trigger` | If nodes agree → local; if disagree → fuse |
| `confidence_router` | If best node confidence >= threshold → local; else fuse |
| `margin_router` | If margin (top1 - top2) >= threshold → local; else fuse |
| `specialist_router` | Per-class reliability table — select best node per predicted class |

### Key Metrics

- `communication_rate`: % samples that trigger fusion
- `oracle_gap`: oracle_best_node_f1 - no_comm_f1
- `bits_saved`: reduction in bits vs always_fuse

### Tests

- `tests/test_selective_communication.py` — 9 tests for routing policies
- `tests/test_specialist_router.py` — 4 tests for specialist routing

## Phase 2.15: Specialist Routing — Pure Node Selection (2026-04-28)

**Goal**: Evaluate which deployable router is closest to oracle_best_node using pure node selection (no fusion).

### Specialist Routers

| Router | Description |
|--------|-------------|
| `no_comm` | Always select node 0 (hand) — baseline |
| `per_class_reliability_router` | Select node with highest validation F1 for predicted class |
| `calibrated_confidence_router` | Temperature-scaled softmax confidence selection |
| `margin_router_v2` | Select node with largest top1-top2 probability margin |
| `validation_learned_router` | Grid-search (a*conf + b*margin + c*reliability) weights on validation |
| `oracle_best_node` | Diagnostic: per-sample optimal selection using ground truth |

### Execution

```bash
# Dry-run
python -m swarm_sense.experiments.specialist_routing.run \
  --config swarm_sense/experiments/configs/phase2_15_specialist_router.yaml \
  --out /tmp/phase2_15_specialist_router --dry-run

# Execute
python -m swarm_sense.experiments.specialist_routing.run \
  --config swarm_sense/experiments/configs/phase2_15_specialist_router.yaml \
  --out /tmp/phase2_15_specialist_router --execute
```

### Key Results
- **Best router**: margin_router_v2_t0.3 (F1=0.8818, gap_to_oracle=0.0364)
- **Oracle gap**: +4.8pp (oracle F1=0.9182 vs no_comm F1=0.8700)
- **Calibrated confidence**: Does NOT help — all temperatures = no_comm level
- **Specialist roles**: Weak — hand dominates most classes

### Output Files
- `results.csv` — all router metrics
- `per_class_specialist_table.csv` — reliability table (node × class → F1)
- `selected_node_distribution.csv` — selection counts per router
- `router_analysis_report.md` — human-readable summary

### Tests
- `tests/test_specialist_routing.py` — 28 tests
- `tests/test_per_class_reliability_router.py` — 19 tests

## Phase 2.17: Literature-Guided Router Zoo + Learned Specialist Router (2026-04-28)

**Goal**: Extend the router zoo with learned routers that can close the oracle gap observed in Phase 2.16 (oracle=0.9014 vs margin_router_v2_t0.3=0.8513, gap=5pp).

### Router Zoo Expansion

Phase 2.17 adds two new router families beyond Phase 2.15's rule-based and reliability-based routers:

**Learned Linear Routers** (validation-set training):
- `learned_rule_grid_router`: grid search over a,b,c,d weights (score = a*conf + b*margin + c*reliability + d*entropy)
- `learned_linear_router`: learned linear weights on validation features (numpy, no sklearn — MCU-compatible)

**Optional**: `tiny_mlp_router` (1-hidden-layer MLP on features → node scores)

### Router Method Map

| Family | Routers | MCU? | Training |
|--------|---------|------|----------|
| Rule-Based | no_comm, always_fuse, margin_router_v2, calibrated_confidence, entropy | Yes | None |
| Reliability-Based | per_class_reliability_router, oracle_best_node | Yes | Val statistics |
| Learned Linear | learned_rule_grid_router, learned_linear_router | Yes | Val set grid search |
| Learned Non-Linear | tiny_mlp_router (optional) | No | Val set SGD |

### Feature Extraction (Phase 2.17 Task B)

Per-node features extracted for learned routers:
- `confidence`: max softmax probability
- `margin`: top1_prob - top2_prob
- `reliability`: node's val F1 for predicted class (per-class) or macro-F1 (global)
- `entropy`: -sum(p * log2(p)) — NEW in Phase 2.17

Feature matrix shape: `(N, num_nodes * 4)` when all 4 features used.

### Execution

```bash
# Dry-run
python -m swarm_sense.experiments.specialist_routing.run \
  --config swarm_sense/experiments/configs/phase2_17_router_zoo.yaml \
  --out /tmp/phase2_17_router_zoo_exec --dry-run

# Execute
python -m swarm_sense.experiments.specialist_routing.run \
  --config swarm_sense/experiments/configs/phase2_17_router_zoo.yaml \
  --out /tmp/phase2_17_router_zoo_exec --execute
```

### Tests
- `tests/test_router_features.py` — 18 tests
- `tests/test_learned_linear_router.py` — 8 tests

### Key Success Criteria
1. learned_rule_grid_router F1 >= margin_router_v2_t0.3 on synthetic
2. learned_linear_router narrows oracle gap on real data
3. All routers produce valid F1 (no NaN)
4. Results include: F1, bits, node distribution, role entropy, oracle gap

## Artifacts Policy

Experiment outputs (`metrics.json`, `results.csv`, `batch_summary.*`) go in user-specified output directories, **not** in the source tree. All output directories are gitignored.

## Referenced By

- `swarm_sense/README.md` — mainline overview
- `swarm_sense/datasets/README.md` — dataset pipeline (produces the NPZ inputs)
