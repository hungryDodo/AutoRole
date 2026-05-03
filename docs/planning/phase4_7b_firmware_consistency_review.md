# Phase 4.7b Firmware Consistency Review

**Date:** 2026-05-02
**Branch:** `phase4.7b-review-validation`

---

## 1. CMakeLists.txt Model Names vs Board-Proven Names

**Finding: CLEAN**

The memsafe model definitions in `CMakeLists.txt` correctly map to board-proven names:

| CMake Variable | Model Data Directory | Model Name | Status |
|---|---|---|---|
| `DSCNN_MEMSAFE_STRIDE2_INT8` | `model_data/dscnn_memsafe_stride2_int8` | ds_cnn_memsafe_stride2 | PRESENT |
| `DSCNN_MEMSAFE_MICRO_INT8` | `model_data/dscnn_memsafe_micro_int8` | ds_cnn_memsafe_micro | PRESENT |
| `DSCNN_MEMSAFE_TINY_STRIDE4_INT8` | `model_data/dscnn_memsafe_tiny_stride4_int8` | ds_cnn_memsafe_stride4 | PRESENT |

All three memsafe model data directories exist with `model_data.cc`, `model_data.h`, and `metadata.json`.

---

## 2. Model Data Directory Contents

```
cnn1d_small/
cnn1d_small_int8/
cnn1d_tiny_int8/
dscnn_memsafe_micro_int8/
dscnn_memsafe_stride2_int8/
dscnn_memsafe_tiny_stride4_int8/
dscnn_v2_small/
dscnn_v2_small_int8/
dscnn_v2_tiny_int8/
sine_hello_world/
```

All expected directories are present. The `dscnn_memsafe_tiny_stride4_int8/` directory contains `model_data.cc`, `model_data.h`, and `metadata.json`.

---

## 3. role_protocol.c Implementation Status

**Finding: PARTIAL STUB**

| Function | Status | Notes |
|---|---|---|
| `role_msg_init` | Real | Zero-initializes message struct |
| `role_encode_msg` | Real | Encodes 16-byte role message |
| `role_decode_msg` | Real | Decodes 16-byte role message |
| `role_msg_size` | Real | Returns `ROLE_PROTOCOL_MSG_SIZE` |
| `role_auction_tick` | **Stub** | Returns `ROLE_ERR_NOT_IMPLEMENTED` |
| `role_auction_select_winner` | **Stub** | Returns `ROLE_ERR_NOT_IMPLEMENTED` |

The encode/decode pipeline is fully implemented. The auction state machine (`role_auction_tick`) and winner selection (`role_auction_select_winner`) are stubs returning `-2`.

**Impact:** The protocol can encode/decode role messages for ESP-NOW transport, but the auction logic itself is not yet implemented. This is acceptable for Phase 4.7b as the firmware structure and model profiling pipeline are validated.

---

## 4. Hardcoded Paths or COM Ports

**Finding: CLEAN**

No occurrences of `/home/appuser` or `COM[0-9]` found in any `.c`, `.h`, or `.cpp` files under `firmware/`.

---

## 5. Summary

| Check | Result |
|---|---|
| Memsafe model names in CMakeLists.txt | PASS — all 3 match board-proven names |
| model_data directories exist | PASS — all directories present with required files |
| role_protocol.c implementation | PARTIAL — encode/decode real, auction functions stubbed |
| Hardcoded paths/COM ports | PASS — none found |

**No blockers identified.** The firmware structure is consistent. The only caveat is that `role_auction_tick` and `role_auction_select_winner` remain stubs, but this does not affect the model profiling or memory-safety validation work completed in Phase 4.7b.