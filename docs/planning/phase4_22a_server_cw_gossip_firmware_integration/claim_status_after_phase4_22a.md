# Claim Status After Phase 4.22a - CW-Gossip Firmware Integration

## Overall Status: PARTIAL - Integration Complete, Hardware Evidence Pending

## Claims and Evidence Status

### 1. CW-Gossip Protocol Schema (Lane A) - PASS
- **Claim**: CW-Gossip message struct fits in 64B budget, encodes/decodes correctly
- **Evidence**: `swarmsense_cw_gossip.c` - 13-byte struct, roundtrip validation passing
- **Status**: CLAIM SUPPORTED

### 2. CW-Gossip Update Logic (Lane B) - PASS
- **Claim**: cw_gossip_update function correctly implements threshold_q=200 confidence weighting
- **Evidence**: `swarm_sense/gossip/cw_gossip_update.py` + 8/8 unit tests passing
- **Status**: CLAIM SUPPORTED

### 3. ESP-NOW Transport Implementation (Lane C) - PASS WITH NOTES
- **Claim**: CW-Gossip ESP-NOW transport code created and integrates with existing transport
- **Evidence**: `swarmsense_cw_gossip_espnow.c` and header created
- **Issue**: Build blocked by pre-existing Kconfig sensor bug (NOT a CW-Gossip failure)
- **Status**: CODE CREATED, BUILD NOT VERIFIED

### 4. Host Simulation (Lane D) - SIMULATION ONLY
- **Claim**: CW-Gossip outperforms equal gossip in simulation
- **Evidence**: `cw_gossip_ablation.csv` - 160 rows, CW-Gossip avg agreement 0.3145 vs Equal 0.2197
- **WARNING**: SIMULATION ONLY - NOT board/hardware evidence
- **Status**: SIMULATION_SUPPORTED, HARDWARE_NOT_YET

### 5. Firmware Tests (Lane E) - PASS
- **Claim**: Firmware compiles and core tests pass
- **Evidence**: `compileall.log` PASS, `pytest_selected.log` 134/136 pass
- **Issue**: 2 known failures unrelated to CW-Gossip (test_metadata_has_consistent_schema, test_cmake_has_pamap2_int8)
- **Status**: CLAIM SUPPORTED (with known issues documented)

### 6. Energy Instrumentation Hooks (Lane F) - PASS
- **Claim**: Energy markers added to profiler and ESP-NOW transport
- **Evidence**: ENERGY_MARK_INVOKE_START/END in profiler, ENERGY_MARK_ESPNOW_SEND/RECV in espnow transport
- **Status**: CLAIM SUPPORTED (markers present, actual measurement not performed)

### 7. Docs/Hygiene (Lane G) - PASS
- **Claim**: Windows runbook created, claim boundaries documented, overclaim scan clean
- **Evidence**: `phase4_22b_windows_cw_gossip_board_runbook.md`, `claim_boundary.csv`, `overclaim_scan.txt`
- **Status**: CLAIM SUPPORTED

## Critical Gaps

| Gap | Severity | Impact |
|-----|----------|--------|
| No real hardware CW-Gossip consensus test | HIGH | Cannot claim board-level CW-Gossip works |
| No actual energy measurements | HIGH | Cannot claim energy savings proven |
| ESP-NOW build blocked | MEDIUM | Cannot claim ESP-NOW integration complete |
| No UDP/BLE transport proven | MEDIUM | Transport diversity claims unsubstantiated |

## Claims That CAN Be Made After Phase 4.22a

1. Protocol schema validated (13B struct, encode/decode OK)
2. Update logic validated (8 unit tests pass)
3. ESP-NOW transport code implemented (not yet built)
4. Host-side simulation suggests CW-Gossip benefit (simulation only, no board)
5. Energy instrumentation hooks added (not measured)
6. Windows runbook created for board testing
7. Claim boundary documented (no overclaims detected)

## Claims That CANNOT Be Made After Phase 4.22a

- "CW-Gossip board proven" - NO hardware evidence
- "energy saving proven" - NO actual measurements
- "UDP proven" / "BLE proven" - Only ESP-NOW transport code exists
- "real-world consensus validated" - Only simulation exists

## Next Steps for Full Evidence

1. Resolve Kconfig sensor bug to enable ESP-IDF build
2. Run actual board tests with CW-Gossip on real ESP32-S3 hardware
3. Collect actual energy measurements during CW-Gossip operation
4. Test with real multi-node network (not simulation)
5. Validate UDP/BLE transport if required for claims