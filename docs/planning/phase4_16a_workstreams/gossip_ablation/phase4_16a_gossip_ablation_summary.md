# Gossip Ablation Results (Phase 4.16a)

## Methodology

- N=3: fully connected, 20 seeds, 6 packet loss levels (0-50%)
- N=5: fully connected, 10 seeds, 6 packet loss levels (0-50%)
- N=10: random geometric graph (r=0.5), 10 seeds, 3 loss levels (0%, 20%, 40%)
- CW-Gossip alpha=0.5, max_rounds=30, epsilon=0.01

## N=3 Results (fully connected, 20 seeds)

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

## N=5 Results (fully connected, 10 seeds)

| Baseline | Mean F1 | Std F1 | Rounds | Bytes | Failure Rate |
|----------|---------|--------|--------|-------|-------------|
| local_only | 0.6600 | 0.2375 | 0.0 | 0 | 0.000 |
| best_single_node | 0.2200 | 0.1077 | 0.0 | 0 | 0.100 |
| majority_vote | 0.2800 | 0.1327 | 1.0 | 0 | 0.100 |
| max_confidence_selector | 0.2200 | 0.1077 | 0.0 | 0 | 0.100 |
| one_shot_weighted_average | 0.2000 | 0.1265 | 1.0 | 310 | 0.200 |
| equal_weight_gossip | 0.2300 | 0.1308 | 3.7 | 457 | 0.150 |
| metropolis_gossip | 0.2333 | 0.1556 | 3.9 | 484 | 0.183 |
| CW-Gossip | 0.2700 | 0.1745 | 6.0 | 738 | 0.150 |
| centralized_oracle | 0.2200 | 0.1077 | 0.0 | 0 | 0.100 |

## N=10 Results (random geometric (r=0.5), 10 seeds)

| Baseline | Mean F1 | Std F1 | Rounds | Bytes | Failure Rate |
|----------|---------|--------|--------|-------|-------------|
| local_only | 0.6800 | 0.1249 | 0.0 | 0 | 0.000 |
| best_single_node | 0.1100 | 0.0943 | 0.0 | 0 | 0.300 |
| majority_vote | 0.1600 | 0.1114 | 1.0 | 0 | 0.200 |
| max_confidence_selector | 0.1100 | 0.0943 | 0.0 | 0 | 0.300 |
| one_shot_weighted_average | 0.2000 | 0.0894 | 1.0 | 589 | 0.100 |
| equal_weight_gossip | 0.2833 | 0.1035 | 9.4 | 1100 | 0.000 |
| metropolis_gossip | 0.2833 | 0.1098 | 9.1 | 1069 | 0.000 |
| CW-Gossip | 0.3600 | 0.1143 | 10.0 | 1170 | 0.000 |
| centralized_oracle | 0.1100 | 0.0943 | 0.0 | 0 | 0.300 |

## CW-Gossip vs Equal-Weight at 20% Packet Loss

| N | CW-Gossip F1 | Equal-Weight F1 | Advantage |
|---|--------------|-----------------|----------|
| 3 | 0.3667 | 0.3333 | +0.0333 *** |
| 5 | 0.2400 | 0.2000 | +0.0400 *** |
| 10 | 0.3500 | 0.2800 | +0.0700 *** |

Note: *** = strong advantage (>1%), ** = modest advantage, * = slight advantage, (negative) = CW-Gossip underperforms

## Analysis

### Does CW-Gossip advantage at 20%% loss hold at N=5? At N=10?

- N=3: CW-Gossip advantage = +0.0333 -> YES
- N=5: CW-Gossip advantage = +0.0400 -> YES
- N=10: CW-Gossip advantage = +0.0700 -> YES

### Where does CW-Gossip underperform the best baseline?

- N=3: CW-Gossip (0.3639) < local_only (0.5667) by 0.2028
- N=5: CW-Gossip (0.2700) < local_only (0.6600) by 0.3900
- N=10: CW-Gossip (0.3600) < local_only (0.6800) by 0.3200

## Honest Caveat

These are **synthetic simulations**, not real ESP-NOW experiments. Results may not generalize to actual radio behavior, propagation effects, or hardware constraints of ESP-NOW mesh networks.
