# Phase 2.45: Representation Evaluation Validity Audit + Multi-node RD Fix

## Goal
Audit Phase 2.4 evaluation logic, fix multi-node RD evaluation so representation affects fusion accuracy, and run a small multi-node sweep.

## Current Phase
Phase 2.45 — IN PROGRESS

## Skills Used
- superpowers:dispatching-parallel-agents
- planning-with-files

## Three Workstreams

### Workstream 1: Evaluation Audit (Task A)
**Owner**: evaluation-auditor
- Write `docs/planning/phase2_45_eval_audit.md`
- Audit current RD evaluation logic in `run.py`
- Determine which Phase 2.4 conclusions are valid vs artifacts of single-node evaluation

### Workstream 2: Node Views + Fusion (Tasks B+C)
**Owner**: node-views-agent
- Create `swarm_sense/experiments/common/node_views.py`
- Create `swarm_sense/experiments/representation_rate_distortion/multinode.py`
- Create tests `tests/test_node_views.py`
- Create `tests/test_multinode_rd_smoke.py`

### Workstream 3: Config + Execution (Tasks D+E+F)
**Owner**: config-exec-agent
- Create `swarm_sense/experiments/configs/phase2_45_multinode_rd.yaml`
- Run preflight checks
- Execute dry-run and execute

## Phase 2.4 Conclusions — Validity Assessment

### VALID (retain):
- "UCI_HAR real path end-to-end pipeline is working"
- "DS-CNN is a strong local model candidate under current F1/parameter view"
- "batch runner and config layer are functional"

### DEMOTED (single-node sanity only):
- "label_only is sufficient for group communication" → only tested single-node argmax
- "no accuracy-vs-bits tradeoff" → only tested single-node prediction
- "DS-CNN is hardware-optimal" → no latency/arena/energy/MACs measured

## Key Insight
Current RD evaluation: train model → extract rep → evaluate (label vs label) → same accuracy
This is tautological: you're comparing `argmax(model(x))` with `argmax(model(x))` for different representations.

Correct RD evaluation: train per-node models → extract reps → fuse → evaluate fusion accuracy against ground truth.
This is the only way representation affects downstream decision.

## UCI_HAR Pseudo-Node Design
3 nodes from 9 UCI_HAR channels:
- node 0: total_acc (channels 0,1,2) — total acceleration
- node 1: body_acc (channels 3,4,5) — body acceleration
- node 2: body_gyro (channels 6,7,8) — body gyroscope

## Fusion Baselines
| Name | Method |
|------|--------|
| single_best_node | Best single-node prediction |
| majority_vote | Label fusion (label_only) |
| average_logits | Full logits averaging |
| topk_fusion | Sparse logit reconstruction |
| embedding_cosine | Embedding similarity fusion |

## Constraints
- epochs: 1 (or 3 max)
- model: mlp (speed) or dscnn (strength) — choose one
- limit_train: 1024, limit_test: 512
- No full sweep — pilot only
- Output to /tmp (not git-tracked)

## Issues Found
1. RD `evaluate_representation()` compares argmax(argmax(logits)) vs argmax(logits) — tautological
2. No multi-node fusion in current RD pipeline
3. Phase 2.4 "no tradeoff" conclusion is an artifact of single-node evaluation
