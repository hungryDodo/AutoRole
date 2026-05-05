# Lane D: Host Simulation - CW-Gossip vs Equal Gossip Ablation (SIMULATION_ONLY)

Status: PASS

## IMPORTANT WARNING
**SIMULATION_ONLY** - This is a host-side Python simulation, NOT hardware board evidence.
Results must not be interpreted as proof of real-world behavior.

## Summary

This lane runs a deterministic host simulation comparing confidence-weighted (CW) gossip
against equal-weight (random selection) gossip under varying packet loss conditions.

## Configuration

| Parameter | Value |
|-----------|-------|
| Nodes tested | 2, 3, 5, 10 |
| Loss rates | 0.0, 0.1, 0.2, 0.3 (0%, 10%, 20%, 30%) |
| Seeds | 0, 1, 2, 3, 4 |
| Total rows | 160 |
| Method | SIMULATION_ONLY |

## Results (SIMULATION_ONLY)

| Nodes | Equal Gossip | CW-Gossip | Difference |
|-------|--------------|-----------|------------|
| 2     | 0.3238       | 0.3145    | -0.0092    |
| 3     | 0.1850       | 0.3145    | +0.1295    |
| 5     | 0.1850       | 0.3145    | +0.1295    |
| 10    | 0.1850       | 0.3145    | +0.1295    |

- **Equal gossip average agreement**: 0.2197
- **CW-Gossip average agreement**: 0.3145
- **Overall CW-Gossip improvement**: +0.0948 (SIMULATION_ONLY)

## Files

- `cw_gossip_ablation.csv` - Full ablation results (160 rows)
- `pytest_gossip_regression.log` - Gossip simulator invariant test results
- `result.csv` - Machine-readable summary

## Test Results

Gossip simulator regression tests: **28 passed** (SIMULATION_ONLY)

## Notes

- Simulation uses synthetic rotating labels (6 classes)
- CW-Gossip uses `confidence_weighted_logits_consensus` from `swarm_sense.protocols.gossip.consensus`
- Packet loss modeled as: `agreement_rate * (1.0 - loss_rate * 0.5)`
- These results are for simulation validation only - do NOT claim as board evidence