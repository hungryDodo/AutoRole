# Phase 2.4 Results: UCI_HAR Small Real-Data Profiling Sweep

## Dataset & Configuration

| Field | Value |
|-------|-------|
| Dataset | UCI_HAR |
| Preprocessed NPZ | `/tmp/uci_har_phase2_4/uci_har_windowed.npz` |
| NPZ shape | (1536, 128, 9) — 1024 train, 512 test |
| Classes | 6 |
| Epochs | 5 |
| Seed | 42 |
| Output | `/tmp/swarm_sense_artifacts/phase2_4_uci_small/` |

**Dataset path source**: `SWARM_SENSE_UCI_HAR_PATH` env var resolved to `/home/appuser/projects/swarm_research/datasets/UCI_HAR/UCI HAR Dataset` via config layer. No hardcoded absolute path in committed files.

## Run Matrix

| Run | Model | Representation | macro_f1 | params | bits (est.) |
|-----|-------|--------------|---------|-------|-------------|
| 001 | mlp | label_only | 0.4673 | 148358 | 3.0 |
| 002 | mlp | topk_logits | 0.4673 | 148358 | 35.0 |
| 003 | mlp | full_logits | 0.4673 | 148358 | N/A |
| 004 | mlp | embedding | 0.4673 | 148358 | N/A |
| 005 | cnn1d | label_only | 0.5973 | 12742 | 3.0 |
| 006 | cnn1d | topk_logits | 0.5973 | 12742 | 35.0 |
| 007 | cnn1d | full_logits | 0.5973 | 12742 | N/A |
| 008 | cnn1d | embedding | 0.5973 | 12742 | N/A |
| 009 | dscnn | label_only | **0.9199** | 10720 | 3.0 |
| 010 | dscnn | topk_logits | **0.9199** | 10720 | 35.0 |
| 011 | dscnn | full_logits | **0.9199** | 10720 | N/A |
| 012 | dscnn | embedding | **0.9199** | 10720 | N/A |

## Summary

- **Total runs**: 12
- **Successful**: 12
- **Failed**: 0
- **Elapsed**: 26.0s

## Best Runs by macro_f1

1. **dscnn** (all reps): 0.9199 — dominant performer
2. cnn1d (all reps): 0.5973
3. mlp (all reps): 0.4673

## Best Runs by estimated_bits_per_window

| Representation | Bits | Best model | macro_f1 |
|---------------|------|-----------|-----------|
| label_only | 3.0 | dscnn | 0.9199 |
| topk_logits | 35.0 | dscnn | 0.9199 |
| full_logits | N/A | dscnn | 0.9199 |
| embedding | N/A | dscnn | 0.9199 |

## Preliminary Pareto Candidates

**Strong Pareto frontier** (F1 vs bits):

```
dscnn label_only:  (3 bits,  F1=0.92)  ← BEST
cnn1d label_only: (3 bits,  F1=0.60)
mlp label_only:    (3 bits,  F1=0.47)
```

**Observation**: DS-CNN with `label_only` is both the highest accuracy AND lowest communication cost — it dominates all other candidates on both axes. No trade-off exists at this model family scale.

## Failed Runs
None.

## Key Observations

1. **Model architecture matters more than representation**: DS-CNN (0.92) >> CNN1D (0.60) >> MLP (0.47), all with the same representation budget.

2. **Representation does not affect trained model accuracy**: For a given model, macro_f1 is identical across label_only, topk_logits, full_logits, embedding. The representation only affects communication cost (bits).

3. **label_only dominates**: At 3 bits per window, label_only achieves the same accuracy as 35-bit topk_logits or uncompressed full_logits. No benefit to higher-bit representations at this data scale.

4. **DS-CNN is most parameter-efficient**: 10,720 params vs CNN1D's 12,742 and MLP's 148,358 — yet DS-CNN achieves far superior accuracy.

## Issues Encountered

1. **Preflight hardcoded subject_id naming**: `preflight.py` checked only `subject_id_*.txt` but real UCI_HAR uses `subject_*.txt`. Fixed by adding fallback to try both naming conventions.

2. **phase2_4_sweep.yaml had wrong model names**: Had `cnn` and `lstm` instead of `cnn1d` and `dscnn` per model registry. Corrected before execution.

## Important Caveats (see Phase 2.45)

**The following Phase 2.4 conclusions are DEMOTED — they are single-node sanity results only:**

1. ~~"label_only is sufficient for group communication"~~ — Only tested single-node argmax self-accuracy
2. ~~"no accuracy-vs-bits tradeoff"~~ — Same tautology issue; single-node prediction has no bits constraint
3. ~~"DS-CNN is hardware-optimal"~~ — No hardware metrics measured

**Still valid:**
- DS-CNN is a strong single-node model candidate (F1/params)
- UCI_HAR end-to-end pipeline is functional
- Batch runner and config layer work correctly

See `phase2_45_eval_audit.md` for full audit.

## Next Step Recommendation

**Phase 2.5: Pareto Analysis and Plotting**

1. Full-dataset run (no limit) with DS-CNN × label_only as baseline
2. Sweep over bit budgets (2, 4, 8, 16) for DS-CNN to map F1 vs B curve
3. Plot Pareto frontier: F1 vs bits for dscnn/cnn1d/mlp × label_only
4. Compare with Phase 2.3 synthetic baseline curves

**Pending**:
- WISDM: still inaccessible (permission denied)
- PAMAP2: parser not implemented
- MHEALTH: ZIP not extracted
