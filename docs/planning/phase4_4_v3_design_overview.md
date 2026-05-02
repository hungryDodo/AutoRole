# AutoRole v3 Design Overview

**Phase:** 4.4-v3
**Date:** 2026-05-02
**Status:** Design Specification

---

## 1. Overview & Motivation

### 1.1 Core Concept: Cellular Differentiation / Autonomous Role Selection

AutoRole v3 implements a **cellular differentiation** paradigm where all network nodes begin as identical units, each containing a shared backbone network and ALL role-specific heads. At runtime, nodes autonomously select their roles through gossip-based auction mechanisms, activating only the backbone plus one role head at a time. This mirrors biological cell differentiation where identical genetic material gives rise to specialized cell types based on environmental signals and positional cues.

### 1.2 Problem Statement

Previous AutoRole versions relied on centralized role assignment or manual configuration. AutoRole v3 eliminates this dependency by distributing role selection authority across the network itself. Each node can:
- Perceive its local context and sensor inputs
- Gossip with neighbors about role assignments and confidence levels
- Participate in deterministic auctions to resolve role conflicts
- Dynamically switch roles without central coordination

### 1.3 Design Goals

1. **Autonomy**: Nodes select roles without central control
2. **Efficiency**: Only one role head active at a time, minimizing memory/compute
3. **Flexibility**: Support for multiple role types and scenarios
4. **Resilience**: Graceful degradation to fallback roles when primary fails
5. **Flash-as-Model-Store**: Leverage external Flash for model storage, preserving SRAM for inference

---

## 2. Architecture Overview

### 2.1 High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         ESP32-S3 Device                         │
│  ┌───────────────┐  ┌───────────────┐  ┌───────────────────────┐ │
│  │    SRAM       │  │    PSRAM      │  │       Flash           │ │
│  │  (Hot Arena)  │  │ (Cold/Fallback│  │  ┌─────────────────┐  │ │
│  │               │  │  Buffers)     │  │  │ Bootloader      │  │ │
│  │  - Inference  │  │               │  │  │ 0x1000          │  │ │
│  │    Working    │  │  - Profiling  │  │  ├─────────────────┤  │ │
│  │    Memory     │  │    Buffers    │  │  │ Partition Table  │  │ │
│  │               │  │               │  │  │ 0x8000          │  │ │
│  │  - Activation │  │  - Cold Data  │  │  ├─────────────────┤  │ │
│  │    Tensors    │  │    Cache      │  │  │ NVS 0x9000      │  │ │
│  │               │  │               │  │  ├─────────────────┤  │ │
│  │  ~200KB       │  │  - Fallback   │  │  │ phy_init 0xe000 │  │ │
│  │  tensor arena │  │    Model      │  │  ├─────────────────┤  │ │
│  │               │  │    Weights    │  │  │ Factory         │  │ │
│  └───────────────┘  └───────────────┘  │  │ 0xd000 (2-3MB)  │  │ │
│                                        │  ├─────────────────┤  │ │
│  ┌─────────────────────────────────────┤  │ Backbone (1MB)  │  │ │
│  │         Role Head Cache             │  │ FAT partition    │  │ │
│  │   (Loaded from Flash on demand)     │  ├─────────────────┤  │ │
│  │   ~50-100KB per active head         │  │ Role Heads (1MB) │  │ │
│  └─────────────────────────────────────┤  │ FAT partition    │  │ │
│                                        │  ├─────────────────┤  │ │
│  ┌─────────────────────────────────────┤  │ Role Registry    │  │ │
│  │         Shared Backbone             │  │ (64KB NVS)       │  │ │
│  │    (Always in Flash, mapped         │  └─────────────────┘  │ │
│  │     into SRAM for inference)        │                        │
│  └─────────────────────────────────────┘                        │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 Memory Hierarchy

| Storage  | Size      | Purpose                           | Access Pattern     |
|----------|-----------|-----------------------------------|--------------------|
| SRAM     | ~200KB    | Hot tensor arena, inference working memory | Random, low-latency |
| PSRAM    | ~8MB      | Cold buffers, profiling data, fallback model cache | Sequential, medium-latency |
| Flash    | 4-16MB    | Shared backbone, all role heads, firmware | Read-only during inference |

### 2.3 Dual-Dimension Role Model

AutoRole v3 distinguishes two orthogonal dimensions of roles:

```
                    PERCEPTION ROLE
           (WHAT the node observes)
    ┌─────────┬─────────┬─────────┬─────────┐
    │  Node   │ Sensor  │ Feature │  Data   │
    │  Type   │ Config  │ Extract │ Source  │
    ├─────────┼─────────┼─────────┼─────────┤
    │SENSING_ │  IMU    │  Time   │ Raw     │
    │GENERAL  │  Only   │  Domain │ Samples │
    ├─────────┼─────────┼─────────┼─────────┤
    │ROLE_    │ Multi-  │  Freq   │ Pre-    │
    │ASSIGNED │ sensor  │  Domain │ processed│
    ├─────────┼─────────┼─────────┼─────────┤
    │ROLE_    │ Relay   │ Pass-   │ Compressed│
    │FALLBACK │ Only    │ through │ Data    │
    └─────────┴─────────┴─────────┴─────────┘
          ▲
          │ COMPUTATION ROLE
          │ (HOW the node processes)
          │ - HAR Head (Human Activity Recognition)
          │ - FAULT Head (Industrial Fault Detection)
          │ - RELAY Head (Data Forwarding)
          │ - FUSION Head (Multi-sensor Fusion)
```

**Phase 4 Focus:** Perception Role ONLY; Computation Role is skeleton.

---

## 3. Flash-as-Model-Store

### 3.1 Flash Partition Layout

```
Flash Address Range    Size      Content
─────────────────────────────────────────────────
0x0000 - 0x0FFF        4KB       Bootloader
0x1000 - 0x7FFF        28KB      Partition Table
0x8000 - 0x8FFF        4KB       NVS (PHY calibration)
0x9000 - 0xDFFF        20KB      NVS (Role Registry, Config)
0xE000 - 0xEFFF        4KB       PHY Init Data
0xF000 - 0xF7FF        2KB       Factory Test Area
0xF800 - 0xFFFFF       ~480KB   Spare / Future Use
0x100000 - 0x1FFFFF   1MB       Backbone Model (FAT)
0x200000 - 0x2FFFFF   1MB       Role Heads (FAT)
```

**Note:** Factory partition (0xd000) holds firmware: 3MB for profiler builds, 2MB for release builds.

### 3.2 Model Storage Format

- **Backbone Model**: Stored in FAT partition, memory-mapped for inference
- **Role Heads**: Individual TFLite models stored as separate files in FAT partition
- **Naming Convention**: `role_har.tflite`, `role_fault.tflite`, `role_relay.tflite`, etc.
- **Metadata**: Each role head has a manifest entry in Role Registry NVS

### 3.3 Lazy Loading Strategy

```
Role Head Load Sequence:
1. Node receives role assignment via CW-Gossip-Role protocol
2. Check if role head already cached in PSRAM fallback area
3. If cached: Map into SRAM tensor arena
4. If not cached: Load from Flash role_heads partition into PSRAM, then map to SRAM
5. Verify model integrity (checksum)
6. Initialize role head (allocate tensor arena space)
7. Begin inference with selected role
```

### 3.4 Flash Access Optimization

- **MMAP vs Copy**: Role heads are memory-mapped when possible to avoid RAM copies
- **Alignment**: All role head models aligned to 4KB boundaries for Flash read efficiency
- **Wear Leveling**: FAT filesystem handles erase cycle distribution
- **Caching**: Flash content cached in PSRAM when same role is frequently used

---

## 4. Role Differentiation Model

### 4.1 Shared Backbone Architecture

All nodes share the same backbone architecture:

```
Input (Sensor Data)
       │
       ▼
┌─────────────────────────────────────────┐
│         SHARED BACKBONE                  │
│  (All nodes: identical architecture)     │
│                                          │
│  ┌─────────────────────────────────┐     │
│  │  Temporal Encoder (1D Conv)     │     │
│  │  - Extracts shared features      │     │
│  │  - 64 filters, kernel=8          │     │
│  └─────────────────────────────────┘     │
│                 │                         │
│                 ▼                         │
│  ┌─────────────────────────────────┐     │
│  │  Spatial Mixer (Attention)      │     │
│  │  - Cross-channel attention       │     │
│  │  - 128 hidden units               │     │
│  └─────────────────────────────────┘     │
│                 │                         │
│                 ▼                         │
│  ┌─────────────────────────────────┐     │
│  │  Shared Embedding (128-D)        │     │
│  │  - Consistent across all nodes   │     │
│  └─────────────────────────────────┘     │
│                 │                         │
└─────────────────┬─────────────────────────┘
                  │
      ┌───────────┼───────────┐
      ▼           ▼           ▼
┌──────────┐ ┌──────────┐ ┌──────────┐
│ HAR Head │ │FAULT Head│ │RELAY Head│
│  (12-D)  │ │  (10-D)  │ │  (1-D)   │
└──────────┘ └──────────┘ └──────────┘
```

### 4.2 Role Head Specifications

| Role Head | Output Dim | Input Domain      | Use Case              |
|-----------|------------|-------------------|-----------------------|
| HAR       | 12 classes | IMU (accel/gyro)  | Human Activity Rec.   |
| FAULT     | 10 classes | Vibration         | Industrial Fault      |
| RELAY     | 1 class    | Any (passthrough) | Data forwarding       |
| FUSION    | 12 classes | Multi-sensor      | Multi-modal fusion    |

### 4.3 Role Confidence Calculation

```
Role_Confidence = β × Class_Confidence + (1 - β) × Position_Match

Where:
- Class_Confidence = max(softmax_output) for target role
- Position_Match = similarity of node position to expected position for role
- β = configurable weight (default: 0.7)
```

### 4.4 Role Switching Protocol

```
1. AUCTION_TRIGGER:
   - Periodic (configurable interval)
   - Or event-driven (confidence drops below threshold)

2. GOSSIP_ROUND:
   - Node broadcasts: [node_id, current_role, confidence, position_vector]
   - Neighbors respond with their assignments and demands

3. AUCTION_EXECUTION:
   - Deterministic ordering by node_id to break ties
   - Highest confidence for requested role wins
   - Auction result written to Role Registry NVS

4. ROLE_ACTIVATION:
   - Previous role head deactivated
   - New role head loaded from Flash (if not cached)
   - State machine transitions to ROLE_ASSIGNED
```

---

## 5. State Machine

### 5.1 Role State Machine

```
                    ┌───────────────┐
                    │     INIT      │
                    │ (Boot/Reset)  │
                    └───────┬───────┘
                            │ firmware loaded
                            ▼
                    ┌───────────────┐
            ┌───────│     SYNC      │───────┐
            │       │ (Network Sync)│       │
            │       └───────┬───────┘       │
            │               │ sync complete │
            │               ▼               │
            │       ┌───────────────┐       │
            │       │SENSING_GENERAL│       │
            │       │ (Default Mode) │       │
            │       └───────┬───────┘       │
            │               │ role assigned│
            │               ▼               │
            │       ┌───────────────┐       │
            │       │ ROLE_ASSIGNED │       │
            │       │ (Active Role) │       │
            │       └───────┬───────┘       │
            │               │               │
            │     ┌─────────┴─────────┐     │
            │     │                   │     │
            │     ▼                   ▼     │
            │ ┌─────────┐     ┌───────────┐ │
            │ │ROLE_    │     │  RELAY    │ │
            │ │FALLBACK │     │(Forwarding│ │
            │ │(Degraded)│    │ Only)     │ │
            │ └─────────┘     └───────────┘ │
            │                             │
            └─────────────────────────────┘
                            │
                            │ timeout / manual reset
                            ▼
                    ┌───────────────┐
                    │     SYNC      │
                    │ (Re-evaluate) │
                    └───────────────┘
```

### 5.2 State Descriptions

| State            | Description                                       | Active Components           |
|------------------|---------------------------------------------------|-----------------------------|
| INIT             | System boot, hardware init, Flash verification    | Bootloader only             |
| SYNC             | Network discovery, neighbor table build, clock sync | Gossip stack, radio        |
| SENSING_GENERAL  | Default sensing, no specialized role active       | Backbone (inference off)   |
| ROLE_ASSIGNED    | Specialized role active (HAR/Fault/etc)          | Backbone + selected head    |
| ROLE_FALLBACK    | Degraded mode, reduced functionality              | Backbone + fallback head   |
| RELAY            | Passthrough mode, forwarding only                 | Minimal backbone, no head   |

### 5.3 State Transitions

```
INIT → SYNC:
  - Firmware verification complete
  - Flash layout validated
  - Network stack initialized

SYNC → SENSING_GENERAL:
  - Neighbor table populated (min 1 neighbor)
  - Clock synchronization achieved

SENSING_GENERAL → ROLE_ASSIGNED:
  - Auction completes successfully
  - Role Registry updated
  - Role head loaded from Flash

ROLE_ASSIGNED → ROLE_FALLBACK:
  - Inference confidence < threshold
  - Model load failure
  - Sensor malfunction detected

ROLE_ASSIGNED → RELAY:
  - Explicit relay command received
  - Node designated as relay by auction

ROLE_FALLBACK → SYNC:
  - Recovery timer expired
  - Manual reset requested

Any State → SYNC:
  - Periodic re-evaluation
  - Topology change detected
```

---

## 6. CW-Gossip-Role Protocol

### 6.1 Protocol Extension Overview

CW-Gossip-Role extends the existing CW-Gossip protocol with role-aware capabilities:

```
Original CW-Gossip Fields:
- src_id: Source node identifier
- seq: Sequence number
- age: Message age
- payload: Application data
- vector_clock: Causality tracking

CW-Gossip-Role Extensions:
- role_state: Current role of source node
- role_confidence: Confidence score for current role
- role_demand: Role this node is auctioning for
- position_vector: Node's perceived position (for position_match)
- auction_bid: Current bid if participating in auction
```

### 6.2 Message Types

```c
enum class RoleMessageType {
    GOSSIP_ROLE_ANNOUNCE = 0xD0,  // Periodic role state broadcast
    GOSSIP_ROLE_REQUEST  = 0xD1,  // Request for specific role
    GOSSIP_ROLE_BID      = 0xD2,  // Auction bid submission
    GOSSIP_ROLE_AWARD    = 0xD3,  // Auction winner notification
    GOSSIP_ROLE_REVOKE   = 0xD4,  // Role release notification
};
```

### 6.3 Gossip Payload Structure

```python
# CW-Gossip-Role Message (Variable Length)
struct CWGossipRoleMessage:
    header:           # 8 bytes - standard CW-Gossip header
        src_id: u16
        seq: u32
        age: u8
        ttl: u8

    role_header:      # 12 bytes - role extension
        msg_type: u8
        role_state: u8
        confidence: f16  # IEEE 754 half-precision
        role_demand: u8
        position_x: f16
        position_y: f16

    payload:          # Variable - role-specific data
        optional[HARState | FaultState | RelayState]
```

### 6.4 Deterministic Auction Algorithm

```python
def deterministic_auction(candidates: List[Candidate], role_demand: Role) -> NodeID:
    """
    Deterministic auction with no central coordinator.
    Tie-breaking by lexicographic node_id ordering.
    """
    # Filter candidates bidding for this role
    eligible = [c for c in candidates if c.role_demand == role_demand]

    if not eligible:
        return NO_ASSIGNMENT

    # Sort by: (1) confidence descending, (2) node_id ascending for ties
    eligible.sort(key=lambda c: (-c.confidence, c.node_id))

    winner = eligible[0]

    # Update Role Registry
    update_role_registry(winner.node_id, role_demand, winner.confidence)

    # Notify all participants
    broadcast_award(winner.node_id, role_demand, winner.confidence)

    return winner.node_id


def update_role_registry(node_id: NodeID, role: Role, confidence: float):
    """Atomic update of role registry in NVS."""
    # Implementation: ESP32 NVS atomic set
    # Key: f"role_{node_id}"
    # Value: JSON {role, confidence, timestamp, epoch}
```

### 6.5 Role Gossip Timing

```
Gossip Interval: 1 second (configurable)
Auction Frequency: Every 10 gossip cycles (10 seconds)
Role Hold Time: Minimum 30 seconds before re-auction
Fallback Detection: 3 consecutive low-confidence inferences
```

---

## 7. Perception × Computation Role Matrix

### 7.1 Orthogonal Role Dimensions

AutoRole v3 decouples role selection into two independent dimensions:

```
                    PERCEPTION ROLE MATRIX
                    ─────────────────────
    Dimension: WHAT the node observes and extracts

    ┌─────────────────┬────────────────────────────────────────┐
    │ Perception Type │ Description                            │
    ├─────────────────┼────────────────────────────────────────┤
    │ RAW_SENSOR      │ Direct sensor passthrough              │
    │ TIME_DOMAIN     │ Time-domain feature extraction         │
    │ FREQ_DOMAIN     │ FFT-based frequency features           │
    │ FUSION           │ Multi-sensor fusion                    │
    │ COMPRESSED       │ Encoded/latent representation          │
    └─────────────────┴────────────────────────────────────────┘

                    COMPUTATION ROLE MATRIX
                    ───────────────────────
    Dimension: HOW the node processes perception input

    ┌─────────────────┬────────────────────────────────────────┐
    │ Computation Type │ Description                           │
    ├─────────────────┼────────────────────────────────────────┤
    │ HAR             │ Human Activity Recognition (12 class)  │
    │ FAULT           │ Industrial Fault Detection (10 class) │
    │ RELAY           │ Data forwarding, no local inference   │
    │ IDLE            │ No computation, sensing only           │
    └─────────────────┴────────────────────────────────────────┘
```

### 7.2 Current Phase 4 Scope: Perception Role Focus

**Phase 4 implementation focuses on Perception Role ONLY.**

- Computation Role is implemented as skeleton/stub
- All nodes use a single computation head (e.g., HAR) during Phase 4
- Perception role differentiation allows nodes to:
  - Select different sensor configurations
  - Apply different preprocessing pipelines
  - Handle different sampling rates

### 7.3 Perception Role Implementation

```python
class PerceptionRole(Enum):
    """Perception role types (Phase 4 focus)."""
    RAW_IMU_6AXIS     = 0x01  # Raw 6-axis IMU (accel + gyro)
    RAW_IMU_9AXIS     = 0x02  # Raw 9-axis IMU (+ magnetometer)
    TIME_FEATURES     = 0x03  # Time-domain features (mean, std, RMS, etc.)
    FREQ_FEATURES     = 0x04  # Frequency-domain features (FFT peaks)
    WINDOWED          = 0x05  # Pre-windowed segments ready for inference
    DECIMATED         = 0x06  # Downsampled for low-power mode


class ComputationRole(Enum):
    """Computation role types (Phase 4 skeleton)."""
    HAR               = 0x10  # Human Activity Recognition (full inference)
    FAULT             = 0x11  # Industrial Fault Detection (stub)
    FUSION            = 0x12  # Multi-sensor fusion (stub)
    RELAY             = 0x13  # Relay only, no local inference (stub)
    IDLE              = 0x14  # Sensing disabled, power save (stub)
```

---

## 8. Dual Scenario Support

### 8.1 Scenario 1: HAR / PAMAP2 (Human Activity Recognition)

**Application Context:**
- Wearable sensors (ESP32-S3 + IMU)
- 12 activity classes: standing, walking, sitting, lying, running, cycling, etc.
- Sampling rate: 100Hz
- Window size: 2.56 seconds (256 samples)
- Overlap: 50%

**Perception Role Variants for HAR:**

| Role ID | Perception Type     | Sensor Config        | Feature Extractor        |
|---------|---------------------|---------------------|--------------------------|
| HAR-RAW | RAW_IMU_6AXIS       | Accel + Gyro        | None (raw to backbone)   |
| HAR-TD  | TIME_FEATURES       | Accel + Gyro        | Time domain stats (24 features) |
| HAR-FD  | FREQ_FEATURES       | Accel + Gyro        | FFT peaks (16 features)  |

**HAR Head Architecture:**

```
Input (128 timesteps × 6 channels)
         │
         ▼
┌────────────────────────────────────────┐
│  Temporal Conv Block                    │
│  Conv1D(64, k=8, stride=1) + BN + ReLU  │
└────────────────────────────────────────┘
         │
         ▼
┌────────────────────────────────────────┐
│  Multi-Head Attention                   │
│  4 heads × 32 units, attention pooling  │
└────────────────────────────────────────┘
         │
         ▼
┌────────────────────────────────────────┐
│  Classification Head                    │
│  Dense(128) + Dropout(0.3) + Dense(12)  │
└────────────────────────────────────────┘
         │
         ▼
Output: 12 class probabilities
```

### 8.2 Scenario 2: Industrial Fault / CWRU (Case Western Reserve University)

**Application Context:**
- Motor bearing fault detection
- Vibration sensors on motor housing
- 10 fault classes: normal + 9 fault types
- Sampling rate: 12kHz (high-frequency vibration)
- Window size: 0.1 seconds (1200 samples)
- Computation-heavy due to high sampling rate

**Perception Role Variants for Industrial:**

| Role ID | Perception Type     | Sensor Config        | Feature Extractor        |
|---------|---------------------|---------------------|--------------------------|
| FAULT-RAW | RAW_SENSOR       | Vibration only      | None (raw to backbone)   |
| FAULT-TD  | TIME_FEATURES    | Vibration           | Time domain (envelope, RMS) |
| FAULT-FD  | FREQ_FEATURES    | Vibration           | FFT + spectral features  |

**Industrial Fault Head Architecture:**

```
Input (512 timesteps × 1 channel)
         │
         ▼
┌────────────────────────────────────────┐
│  Wavelet Packet Decomposition           │
│  4 levels, 'db4' wavelet                │
└────────────────────────────────────────┘
         │
         ▼
┌────────────────────────────────────────┐
│  Feature Extraction                    │
│  Energy distribution across subbands   │
└────────────────────────────────────────┘
         │
         ▼
┌────────────────────────────────────────┐
│  Classification Head                    │
│  Dense(64) + Dense(10)                  │
└────────────────────────────────────────┘
         │
         ▼
Output: 10 class probabilities
```

### 8.3 Scenario Switching

Nodes can switch between HAR and Industrial scenarios via firmware update or scenario flag in Role Registry. Flash layout supports both backbone variants (HAR-backbone, Fault-backbone).

---

## 9. Memory Layout

### 9.1 Complete Flash Map (8MB Flash Device)

```
┌──────────────┬─────────────┬──────────────────────────────────────┐
│ Address      │ Size        │ Content                               │
├──────────────┼─────────────┼──────────────────────────────────────┤
│ 0x00000      │ 4KB         │ Bootloader (esptool.py default)       │
│ 0x01000      │ 28KB        │ Partition Table                       │
│ 0x08000      │ 4KB         │ NVS: phy_init (RF calibration)        │
│ 0x09000      │ 20KB        │ NVS: Role Registry + Config            │
│ 0x0E000      │ 4KB         │ PHY Init Data                          │
│ 0x0F000      │ 2KB         │ Factory Test Area                      │
│ 0x100000     │ 1MB         │ Backbone Model (FAT partition)         │
│ 0x200000     │ 1MB         │ Role Heads (FAT partition)             │
│ 0x300000     │ 1MB         │ Profiling Data / Model Zoo (FAT)       │
│ 0x400000     │ 1MB         │ Spare / OTA Scratch                    │
│ 0x500000     │ 1MB         │ Spare / Future Expansion                │
│ 0x600000     │ 2MB         │ Factory App (Profiler: 3MB / Release: 2MB) │
└──────────────┴─────────────┴──────────────────────────────────────┘
```

### 9.2 SRAM Memory Map (200KB Total)

```
┌─────────────────────────────┬────────────────┬────────────────────────┐
│ Region                      │ Size           │ Purpose                 │
├─────────────────────────────┼────────────────┼────────────────────────┤
│ Flash MMAP Buffer           │ 32KB           │ Flash read buffer      │
│ Backbone Activation         │ 48KB           │ Backbone forward pass  │
│ Role Head Activation        │ 48KB           │ Active head forward pass│
│ Gossip Rx/Tx Buffer         │ 16KB           │ Protocol buffers        │
│ Tensor Arena (remaining)    │ ~56KB          │ TFLite inference arena  │
└─────────────────────────────┴────────────────┴────────────────────────┘
```

### 9.3 PSRAM Memory Map (8MB)

```
┌─────────────────────────────┬────────────────┬────────────────────────┐
│ Region                      │ Size           │ Purpose                 │
├─────────────────────────────┼────────────────┼────────────────────────┤
│ Role Head Cache             │ 4MB            │ Cached role heads       │
│ Fallback Model Cache        │ 2MB            │ Fallback inference      │
│ Profiling Buffers           │ 1MB            │ Energy profiling data   │
│ Gossip History              │ 512KB          │ Recent gossip messages  │
│ Feature History             │ 256KB          │ Time-series feature buf │
│ Spare                       │ 256KB          │ Future expansion        │
└─────────────────────────────┴────────────────┴────────────────────────┘
```

### 9.4 Role Registry NVS Layout

```
NVS Namespace: "role_reg"

Keys:
  role_assignments     → JSON {node_id: {role, confidence, epoch, timestamp}}
  node_position        → JSON {x: float, y: float, z: float}
  role_preferences     → JSON {node_id: [preferred_role_list]}
  auction_config       → JSON {interval_s, min_confidence, beta_weight}
  scenario_flags       → JSON {current_scenario: "HAR"|"FAULT", version}
```

---

## 10. Implementation Phases

### 10.1 Phase 4.4 (Current): Core Infrastructure

- [ ] Flash layout finalization
- [ ] Role Registry NVS implementation
- [ ] Basic state machine (INIT → SYNC → SENSING_GENERAL)
- [ ] Flash MMAP infrastructure for model loading
- [ ] PSRAM cache manager for role heads

**Deliverable:** Firmware boots, loads backbone from Flash, basic gossip works.

### 10.2 Phase 4.5: Role Head Loading

- [ ] Lazy loading of role heads from FAT partition
- [ ] Role head integrity verification (checksum)
- [ ] PSRAM caching of recently used role heads
- [ ] Memory-mapped Flash access optimization

**Deliverable:** Role head can be loaded on demand from Flash.

### 10.3 Phase 4.6: Auction Protocol

- [ ] CW-Gossip-Role protocol implementation
- [ ] Deterministic auction algorithm
- [ ] Role confidence calculation (β-weighted)
- [ ] Role Registry atomic updates

**Deliverable:** Nodes can autonomously assign roles via auction.

### 10.4 Phase 4.7: Perception Role Differentiation

- [ ] Multiple perception pipeline implementations
- [ ] Sensor configuration switching
- [ ] Perception role selection based on node type
- [ ] Feature extraction variants (time/freq domain)

**Deliverable:** Nodes with different perception roles coexist in network.

### 10.5 Phase 4.8: Computation Role Skeleton

- [ ] HAR head integration (primary)
- [ ] FAULT/RELAY/FUSION head stubs
- [ ] Role switching mechanism
- [ ] State machine: ROLE_ASSIGNED, ROLE_FALLBACK, RELAY

**Deliverable:** Computation role switch works (skeleton for non-HAR).

### 10.6 Phase 4.9: Integration & Validation

- [ ] Dual-scenario validation (HAR + Industrial)
- [ ] Energy measurement integration
- [ ] Network resilience testing
- [ ] Performance benchmarking

**Deliverable:** Full system integration complete.

---

## 11. Key Design Decisions

### 11.1 Flash-MMapped Model Storage

**Decision:** Store backbone and all role heads in Flash, memory-map for inference rather than copying to SRAM.

**Rationale:**
- SRAM is limited (~200KB) but Flash is abundant (4-16MB)
- Avoids RAM bloat from storing all model weights
- Trade-off: Slightly longer inference latency for Flash reads

**Alternative Considered:** Copy all models to PSRAM on boot.
- Rejected: Would consume 4-8MB PSRAM permanently, leaving less for buffers.

### 11.2 Deterministic Auction (vs. Randomized)

**Decision:** Use deterministic auction with node_id tie-breaking instead of random selection or central coordinator.

**Rationale:**
- No central point of failure
- Reproducible results for debugging
- No cryptographically secure randomness needed
- Simple to implement and verify

**Alternative Considered:** Randomized tie-breaking with PRNG.
- Rejected: Harder to reproduce/debug, potential for bias accusations.

### 11.3 NVS Role Registry (vs. In-Memory Only)

**Decision:** Persist role assignments in NVS flash storage, not just in-memory.

**Rationale:**
- Survives reboots and power cycles
- Enables crash recovery without full re-auction
- Provides audit trail of role history

**Alternative Considered:** Pure in-memory with gossip propagation.
- Rejected: Network-wide re-auction required after any node reboot.

### 11.4 β-Weighted Confidence (vs. Raw Confidence)

**Decision:** Role confidence = β × class_confidence + (1-β) × position_match.

**Rationale:**
- Combines inference confidence with positional suitability
- β parameter allows tuning (default 0.7 favors inference)
- Position match accounts for physical node placement suitability

**Alternative Considered:** Pure class confidence only.
- Rejected: Ignores spatial context, may assign wrong roles to poorly positioned nodes.

### 11.5 Perception × Computation Orthogonality

**Decision:** Treat perception and computation roles as independent dimensions.

**Rationale:**
- Cleaner separation of concerns
- Easier to add new perception types without touching computation
- Supports scenario where same computation head serves different sensors

**Alternative Considered:** Flat role enumeration (HAR-RAW, HAR-FREQ, FAULT-RAW, etc.).
- Rejected: Creates O(n×m) role combinations, harder to manage.

---

## 12. Open Questions

### 12.1 Auction Convergence

**Q:** Under what network conditions does the deterministic auction converge quickly?
**A:** Simulation needed. Initial hypothesis: O(log n) rounds for n nodes, assuming stable topology.

### 12.2 Role Oscillation Prevention

**Q:** How to prevent nodes from rapidly oscillating between roles (thrashing)?
**A:** Proposal: Role hold time (minimum 30s), cooldown after role switch, hysteresis in confidence threshold.

### 12.3 Partial Network Partition

**Q:** How does the auction behave when network splits into disconnected components?
**A:** Each partition runs independent auctions. On re-merge, re-auction triggered by topology change.

### 12.4 Flash Wear Leveling

**Q:** With frequent role registry updates, will Flash wear be a concern?
**A:** NVS handles wear leveling internally. Role registry writes are infrequent (on role change only, not per inference).

### 12.5 Computation Role Skeleton Scope

**Q:** For Phase 4, how complete should non-HAR computation roles be?
**A:** Stub implementations that return fixed outputs for protocol completeness. Full implementation deferred to Phase 5+.

### 12.6 Backbone Update Mechanism

**Q:** How to update shared backbone without reflashing all nodes?
**A:** OTA update with dual-factory slot scheme. Future work: incremental backbone patches.

---

## Appendix A: Glossary

| Term                     | Definition                                                    |
|--------------------------|---------------------------------------------------------------|
| Cell Differentiation     | Biological metaphor: identical cells becoming specialized     |
| Role Head                | Task-specific neural network output layer                    |
| Backbone                 | Shared feature extraction network common to all roles        |
| Flash-as-Model-Store     | Using external Flash to store models instead of SRAM         |
| PSRAM                    | Pseudo-SRAM, external memory on ESP32-S3, 8MB               |
| Tensor Arena             | TFLite inference working memory in SRAM                       |
| CW-Gossip-Role           | Extended gossip protocol with role-awareness                  |
| NVS                      | Non-Volatile Storage, ESP32 flash-based key-value store       |
| β (beta)                 | Weighting factor in role confidence formula                  |

## Appendix B: Reference Documents

| Document                          | Phase   | Description                              |
|-----------------------------------|---------|------------------------------------------|
| phase4_3_design_overview.md       | 4.3     | Previous design overview                |
| phase4_3_partition_design.md      | 4.3     | Flash partition specification            |
| phase4_3_psram_hot_cold_expert_plan.md | 4.3 | PSRAM memory management plan      |
| phase4_3_communication_protocol_plan.md | 4.3 | Protocol design              |
| phase4_2b_model_zoo_design.md      | 4.2b    | Model storage design                     |
| phase3_3_model_export_contract.md | 3.3     | TFLite model export specification        |

---

**End of AutoRole v3 Design Overview**
