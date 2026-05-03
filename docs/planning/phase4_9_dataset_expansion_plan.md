# Phase 4.9: Dataset Expansion Plan

## Overview
Phase 4.9 adds industrial fault datasets (CWRU bearing data) alongside the existing HAR datasets. This enables the swarm to handle both human activity recognition and industrial machine health monitoring.

## HAR Datasets (Existing + Extensions)

### PAMAP2 (Primary HAR Dataset)
- Status: Parser exists at `swarm_sense/datasets/parsers/pamap2.py`
- Protocol subjects 101-104, optional 105-109
- 100Hz IMU, heart rate at ~9Hz
- 12 activity classes + 1 transient (filtered)
- Sensor positions: hand (wrist), chest, ankle
- 54 columns total (timestamp, activityId, heartRate, 18 hand + 18 chest + 18 ankle)
- **Phase 4.9 use**: Primary training/test data for HAR tasks

### MHEALTH (Existing)
- Status: Parser exists at `swarm_sense/datasets/parsers/mhealth.py`
- 12 activities, multiple sensor locations (chest, ankle, lower arm)
- **Phase 4.9 use**: Secondary validation dataset

### UCI HAR (Existing)
- Status: Parser exists at `swarm_sense/datasets/parsers/uci_har.py`
- 30 subjects, 6 activities
- Smartphone sensors (accelerometer + gyroscope)
- **Phase 4.9 use**: Quick sanity checks, lighter than PAMAP2

### OPPORTUNITY (Future/Skeleton)
- Status: No parser yet
- Complex sensor suit for activity recognition
- Multiple subjects, scaffold-like sensor positions
- **Phase 4.9 use**: Low priority (skeleton only)

## Industrial Fault Datasets

### CWRU (Case Western Reserve University) — Primary
- Status: Parser stub exists at `swarm_sense/datasets/parsers/cwru.py`
- **Phase 4.9 priority**: Complete the parser implementation
- Data: 12kHz or 48kHz motor current + accelerometer
- Fault types: normal, ball, inner race, outer race
- Fault severities: 0.007", 0.014", 0.021" diameters
- Use case: Bearing fault classification in motor-driven equipment

### MFPT (Future)
- Status: No parser
- Machinery Failure Prevention Technology dataset
- Gear and bearing fault data
- **Phase 4.9 use**: Future expansion

### PU (Paderborn University) (Future)
- Status: No parser
- Bearing fault dataset with mixed fault types
- **Phase 4.9 use**: Future expansion

## Dataset Integration Strategy

### Unified Contract
All datasets must conform to the contract defined in `swarm_sense/datasets/contract.py`:
- `X`: (N, window_size, channels) float32
- `y`: (N,) int labels
- `metadata`: dict with dataset-specific info

### Windowing
- HAR: 1 second windows at 100Hz → 100 samples
- CWRU: TBD (likely 128 or 256 samples at effective rate)

### Normalization
- Z-score per channel within each dataset
- For CWRU: normalize each channel independently

## Dataset Expansion Tasks

| Task | Status | Notes |
|------|--------|-------|
| PAMAP2 parser | Done | Fully implemented |
| MHEALTH parser | Done | Fully implemented |
| UCI HAR parser | Done | Fully implemented |
| CWRU parser stub | Done | Needs real .mat file support |
| CWRU pilot config | Pending | Experiment config for CWRU |
| CWRU parser full | Future | scipy.io.loadmat implementation |
| OPPORTUNITY skeleton | Future | Low priority |

## CWRU Integration with HAR Swarm

The CWRU dataset enables a dual-mode swarm:
1. **HAR mode**: PAMAP2/MHEALTH/UCI HAR with perception roles (WRIST/CHEST/ANKLE)
2. **Industrial mode**: CWRU with FAULT_BEARING perception role

Role switching between modes would be triggered by:
- Task context (HAR vs. industrial inspection)
- Manual override
- Automatic based on data stream characteristics

## Pilot Experiment Plan

1. Run PAMAP2 3-node role assignment simulation (done in role_assignment_sim.py)
2. Create CWRU pilot experiment config
3. Test CWRU parser on real data files (when available)
4. Validate role assignment with CWRU data

## Notes

- No real CWRU .mat files in repository (would be large binary)
- Parser currently generates synthetic data matching CWRU schema
- Need scipy.io.loadmat for real implementation
- CWRU data can be downloaded from CWRU website (requires registration)