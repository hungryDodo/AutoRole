# Phase 4.9: Role Differentiation Plan

## Role Taxonomy

### Perception Roles (Hardware/Sensor Context)
| Role | Description | Physical Position | Dataset |
|------|-------------|-------------------|---------|
| GENERAL | Generic HAR inference | any | PAMAP2, UCI HAR, MHEALTH |
| WRIST | Wrist-mounted sensor | wrist | PAMAP2 (hand) |
| CHEST | Chest-mounted sensor | chest | PAMAP2 (chest), MHEALTH |
| ANKLE | Ankle-mounted sensor | ankle | PAMAP2 (ankle) |
| FAULT_BEARING | Industrial bearing fault detection | machine | CWRU |
| FAULT_ANOMALY | Industrial anomaly detection | machine | (future) |

### Computation Roles (Task Context)
| Role | Description |
|------|-------------|
| SENSE | Sensor collection and buffering |
| RELAY | Forward data/metadata to neighbors |
| JUDGE | Local inference (classification/regression) |
| LEARNER | Model update/training (gradient aggregation) |
| IDLE | Sleep/power save mode |

## Role Assignment Policy

### Factor Weights
```
factor_weights = {
    'local_confidence': 0.35,      # How confident is our own inference?
    'neighbor_confidence': 0.20,   # How confident is the neighbor's report?
    'sensor_position': 0.25,      # Physical position matches task?
    'resource_state': 0.15,        # Memory/CPU availability
    'energy_state': 0.05,         # Battery level (placeholder)
    'comm_quality': 0.00,         # Link quality (placeholder, TBD)
}
```

### Role Selection Rules (Priority Order)

**Perception role** is determined by:
1. Dataset context (HAR vs industrial fault)
2. Sensor mounting position (wrist/chest/ankle/machine)
3. If confidence is low and neighbor confidence is high → RELAY

**Computation role** is determined by:
1. energy_state < threshold → IDLE
2. resource_state < threshold → RELAY
3. local_confidence > threshold → JUDGE
4. local_confidence < threshold AND neighbor available → RELAY
5. default → JUDGE

### Threshold Defaults
```python
CONFIDENCE_THRESHOLD_HIGH = 0.80
CONFIDENCE_THRESHOLD_LOW = 0.50
ENERGY_THRESHOLD = 0.20  # Below 20% battery → IDLE
RESOURCE_THRESHOLD = 0.30  # Below 30% memory → RELAY
```

## Role Switching Sequence

```
State: [perception_role, computation_role]
Transitions:
  START → [GENERAL, JUDGE]
  conf_low + neighbor_high → [same, RELAY]
  energy_low → [same, IDLE]
  resource_low → [same, RELAY]
  role_mismatch → [new, JUDGE]
  shutdown → [GENERAL, IDLE]
```

### Minimal Switching Protocol
1. Evaluate all factors each round
2. Compare current roles vs. computed roles
3. If different → announce role_switch to neighbors
4. Execute new role immediately (no waiting for ACK)

## Simulation vs. Hardware Requirements

### Can Simulate Now
- Role taxonomy and enums
- Role assignment policy (rule-based)
- Role switching sequence (no actual hardware)
- 3-node PAMAP2 role assignment simulation
- Confidence propagation

### Needs Board/Hardware
- Real sensor data from wrist/chest/ankle
- Battery level monitoring
- Memory/CPU profiling under load
- Actual role execution (not just assignment)
- Energy-aware role switching

### Can Prototype with Mock
- Sensor position detection (mock calibration)
- Resource state monitoring (simulated)
- Energy state (simulated from battery model)

## Implementation Notes

- Roles are defined in `swarm_sense/roles/` (to be created)
- Role assignment logic in `role_assignment_sim.py` (simulation)
- For real hardware: roles would be posted to a role_manager singleton
- Role switching uses a lightweight announce protocol (no consensus needed)