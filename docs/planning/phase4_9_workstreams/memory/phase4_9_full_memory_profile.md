# Phase 4.9 Layer 1: Memory Profile Summary

## Overview
- Total candidates analyzed: 50
- Estimated arena range: 4.0KB - 32.0KB
- Average estimated arena: 22.2KB
- ESP32 arena limit: 80KB
- CNN1D_SMALL_INT8 baseline arena: 64.0KB

## Risk Assessment
- Blocked (exceeds 80KB limit): 0
- High risk (>70% of limit): 0
- Exceeds baseline (64KB): 0

## Candidates Exceeding ESP32 Limit (80KB)

*No candidates exceed the ESP32 80KB limit.*

## Top 10 Candidates by Score (Memory Summary)

| Rank | Score | Arena KB | vs Baseline | Risk |
|------|-------|----------|-------------|------|
| 1 | 0.9995 | 8.0 | 0.12x | low |
| 2 | 0.9992 | 8.0 | 0.12x | low |
| 3 | 0.9992 | 8.0 | 0.12x | low |
| 4 | 0.9990 | 16.0 | 0.25x | low |
| 5 | 0.9990 | 16.0 | 0.25x | low |
| 6 | 0.9979 | 32.0 | 0.50x | low |
| 7 | 0.9973 | 32.0 | 0.50x | low |
| 8 | 0.9972 | 32.0 | 0.50x | low |
| 9 | 0.9960 | 32.0 | 0.50x | low |
| 10 | 0.9950 | 8.0 | 0.12x | low |

## Full Profile Data

Full CSV: `docs/planning/phase4_9_workstreams/memory/phase4_9_full_memory_profile.csv`

## Methodology

- **Static estimation only** (not actual TFLite profiling)
- Uses float32 (4 bytes/element) for conservative memory bounds
- INT8 would reduce memory by ~4x but is not computed here
- Arena estimation traces peak activation across all layers
- Does NOT account for weights (only intermediate activations)

## Risk Levels

- **low**: arena < 32KB (40% of 80KB limit)
- **medium**: arena 32-56KB (40-70% of limit)
- **high**: arena 56-80KB (70-100% of limit)
- **blocked**: arena > 80KB (exceeds limit)