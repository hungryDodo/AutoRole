# Role Auction Ablation Results

| Baseline | Mean Accuracy | Std | Stable Round | Flapping |
|----------|---------------|-----|--------------|----------|
| static_role | 0.0000 | 0.0000 | 0.0 | 0.0 |
| random_role | 0.3833 | 0.2179 | 20.0 | 19.6 |
| round_robin_role | 0.0000 | 0.0000 | 20.0 | 20.0 |
| max_confidence_role | 0.5833 | 0.3476 | 1.0 | 1.0 |
| role_auction | 1.0000 | 0.0000 | 1.0 | 1.0 |
| oracle_role | 1.0000 | 0.0000 | 1.0 | 1.0 |

**Key findings:**
- role_auction accuracy: 1.0000 vs static_role: 0.0000
- role_auction accuracy: 1.0000 vs max_confidence_role: 0.5833
- role_auction flapping: 1.0 (lower = more stable)
