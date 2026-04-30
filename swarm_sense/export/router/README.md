# Margin Router v2 t0.3 - ESP32-S3 Deployment

Fixed-point margin-based specialist router for distributed sensor fusion on ESP32-S3 MCUs.

## Overview

The margin router selects the best specialist node based on prediction margin (confidence gap between top-2 classes). When margins are low (indicating uncertainty), it falls back to the highest-confidence node.

## Files

| File | Description |
|------|-------------|
| `margin_router.h` | C header with structs and function declarations |
| `margin_router.c` | C implementation (pure C, no malloc) |
| `export_margin_router.py` | Python export script for configuration |
| `router_config.json` | JSON metadata |
| `router_config_auto.h` | Auto-generated C header (from export script) |
| `configs/margin_router_v2_t0_3.yaml` | YAML hardware config |

## Usage

### 1. C Integration

```c
#include "margin_router.h"

// Initialize messages from each node
router_msg_t msgs[3];
msgs[0] = (router_msg_t){.node_id=0, .predicted_label=2, .confidence_q=800, .margin_q=512, .seq_id=1, .timestamp_ms=1000};
msgs[1] = (router_msg_t){.node_id=1, .predicted_label=2, .confidence_q=950, .margin_q=300, .seq_id=1, .timestamp_ms=1001};
msgs[2] = (router_msg_t){.node_id=2, .predicted_label=5, .confidence_q=700, .margin_q=400, .seq_id=1, .timestamp_ms=1002};

// Initialize config
router_config_t cfg;
router_init_default(&cfg);
// cfg.threshold_q = 307 (0.3 * 1024)
// cfg.num_nodes = 3
// cfg.fallback_policy = FALLBACK_HIGHEST_CONFIDENCE

// Select specialist node
int selected = select_specialist_node(msgs, 3, &cfg);
// Returns: 1 (chest) - highest margin (512) >= threshold (307)
```

### 2. Python Export

```bash
# Generate configuration files
python export_margin_router.py --output-dir .

# With custom threshold
python export_margin_router.py --threshold 0.25 --scale 1024 --output-dir .

# Load from existing JSON
python export_margin_router.py --config-json router_config.json --output-dir .
```

## Algorithm

```
margin_router_v2:
  1. For each node: compute margin = max_prob - second_max_prob
  2. Find node with maximum margin
  3. If max_margin >= threshold:
       -> select that node
     Else:
       -> fallback to node with highest confidence
```

## Fixed-Point Representation

| Variable | Type | Scale | Example |
|----------|------|-------|---------|
| margin_q | int16 | 1024 | 512 = 0.5 margin |
| confidence_q | int16 | 1024 | 800 = 0.78 confidence |
| threshold_q | int16 | 1024 | 307 = 0.3 threshold |

## Node Assignments

| ID | Position | Channels |
|----|----------|----------|
| 0 | wrist | 15-24 |
| 1 | chest | 1-4 |
| 2 | ankle | 6-15 |

## Memory Footprint

- `router_msg_t`: 12 bytes
- `router_config_t`: 4 bytes
- **Total static RAM**: ~40 bytes (3 messages + config)
- **No malloc/dynamic allocation**

## Expected Performance

| Dataset | F1 Score | Std |
|---------|----------|-----|
| PAMAP2 | 0.851 | 0.032 |
| MHEALTH | 0.770 | 0.014 |

## Build

```bash
# Compile as part of ESP-IDF project
# Add margin_router.c to COMPONENT_SRCS
# Add margin_router.h to COMPONENT_INCLUDES
```

## License

Part of SwarmSense project.