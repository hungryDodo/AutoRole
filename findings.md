# Phase 4.4-v3d Findings

## DS-CNN v2 Memory Blocking Analysis

### Root Cause
DS-CNN v2 peak tensor (1, 128, 9, 64) = 294,912 bytes (288 KB)
- Shape: (batch=1, time=128, channels=9, filters=64)
- This is the intermediate activation after depthwise conv
- INT8 quantization reduces weight storage but NOT activation tensor shape
- INT8 dequantization uses scale/zero_point — does not change tensor dimensions

### Why tiny variant didn't help
- DSCNNBaseline uses hidden_channels=32 but tflite shows (1,128,9,64)
- The tiny variant may not have been regenerated with reduced channels
- Or the architecture has a fixed shape bottleneck regardless of hidden_channels

### Memory Reduction Strategies

1. **Stride2 at first conv**: 128→64 time steps → peak 144KB
2. **Early pooling after first conv**: 128→64 or 128→32
3. **Reduced temporal input**: 128→64 window
4. **Fewer filters**: 64→32 channels → peak 144KB (if shape allows)
5. **Depthwise first then pointwise**: Same peak shape issue

### Target Thresholds
- < 32KB: Very safe (like CNN1D)
- < 64KB: Acceptable for ESP32-S3 DRAM
- < 96KB: Marginal but potentially usable
- < 128KB: Passes DRAM pre-filter (284KB total)
- > 128KB: BLOCKED

### DS-CNN v2 vs CNN1D Architecture Comparison

DS-CNN v2:
- DWConv1D(9, 64, kernel=7) → (1, 128, 9, 64) = 288KB peak
- PointConv1D(64, 128) → large intermediate
- GlobalAveragePool → (1, 1, 1, 128)

CNN1D:
- Conv1D(9, 32, kernel=7) → (1, 1, 128, 32) = 16KB peak
- Conv1D(32, 32) → smaller intermediate
- GlobalAveragePool → (1, 1, 1, 32)

CNN1D's peak tensor is 18x smaller because its first conv reduces spatial dims early.

### ESP-DL Parallel Feasibility Route

Current status: Marked as "NO branch" — needs correction.
Key points:
- ESP-DL does NOT support BatchNorm natively
- DS-CNN needs BatchNorm folding before export to .espdl
- ESP-DL lacks lazy loading (model must fit in memory at startup)
- TFLM+ESP-NN is primary route (working)
- ESP-DL is future comparison/spike route, not blocking

### Candidate Configs to Generate

1. dscnn_memsafe_stride2_int8: stride2 at first DWConv → ~144KB peak
2. dscnn_memsafe_early_pool_int8: maxpool after first conv → ~144KB peak
3. dscnn_memsafe_short_window64_int8: window 128→64 → ~144KB peak
4. dscnn_memsafe_micro_int8: stride2 + reduced filters 64→32 → ~72KB peak
5. dscnn_memsafe_tiny_stride4_int8: stride4 at start → ~72KB peak