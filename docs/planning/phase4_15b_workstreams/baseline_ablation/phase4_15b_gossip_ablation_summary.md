# Gossip Ablation Results

## N=3 Results

| Baseline | Mean F1 | Std F1 | Rounds | Bytes | Failure Rate |
|----------|---------|--------|--------|-------|-------------|
| local_only | 0.5667 | 0.3000 | 0.0 | 0 | 0.100 |
| best_single_node | 0.2000 | 0.2211 | 0.0 | 0 | 0.500 |
| majority_vote | 0.2500 | 0.2075 | 1.0 | 0 | 0.350 |
| max_confidence_selector | 0.2000 | 0.2211 | 0.0 | 0 | 0.500 |
| one_shot_weighted_average | 0.3167 | 0.2466 | 1.0 | 93 | 0.300 |
| equal_weight_gossip | 0.3444 | 0.2470 | 2.8 | 175 | 0.258 |
| metropolis_gossip | 0.3417 | 0.2489 | 3.1 | 193 | 0.242 |
| CW-Gossip | 0.3639 | 0.2617 | 4.7 | 292 | 0.242 |
| centralized_oracle | 0.2000 | 0.2211 | 0.0 | 0 | 0.500 |

## N=5 Results

| Baseline | Mean F1 | Std F1 | Rounds | Bytes | Failure Rate |
|----------|---------|--------|--------|-------|-------------|
| local_only | 0.6700 | 0.1926 | 0.0 | 0 | 0.000 |
| best_single_node | 0.1900 | 0.1179 | 0.0 | 0 | 0.200 |
| majority_vote | 0.2400 | 0.1356 | 1.0 | 0 | 0.150 |
| max_confidence_selector | 0.1900 | 0.1179 | 0.0 | 0 | 0.200 |
| one_shot_weighted_average | 0.2100 | 0.1338 | 1.0 | 310 | 0.200 |
| equal_weight_gossip | 0.2217 | 0.1311 | 3.7 | 461 | 0.167 |
| metropolis_gossip | 0.2417 | 0.1610 | 3.5 | 437 | 0.167 |
| CW-Gossip | 0.2500 | 0.1737 | 6.1 | 762 | 0.183 |
| centralized_oracle | 0.1900 | 0.1179 | 0.0 | 0 | 0.200 |
