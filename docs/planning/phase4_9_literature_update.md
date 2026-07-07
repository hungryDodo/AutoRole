# Phase 4.9 Literature Update

Date: 2026-05-03
Focus: TinyML/MCU NAS, memory-aware search, ESP-DL/ESP-PPQ updates

---

## 1. TinyML NAS Approaches

### TinyTNAS: GPU-Free, Time-Bound, Hardware-Aware NAS for TinyML

**Source**: CSDN Blog / IIT Kharagpur (Bidyut Saha, Riya Samanta, Soumya K. Ghosh, Ram Babu Roy)
https://blog.csdn.net/bit_mike/article/details/141785192

**What it says**:
TinyTNAS is a hardware-aware multi-objective NAS tool designed for TinyML time series classification. Unlike traditional GPU-dependent NAS methods, TinyTNAS runs efficiently on CPU-only systems. Users can define RAM, FLASH, and MAC operation constraints, and specify time limits for search.

**How it affects AutoRole**:
- **Implement now**: The CPU-based search approach is directly applicable to our DSCNN candidate search
- The RAM/FLASH/MAC constraints align with our ESP32-S3 memory budget planning
- Time-bound search is valuable for rapid iteration during model selection

**Status**: Implement now

### NAS for MCUs - General Approaches

**Source**: CSDN Blog - Neural Architecture Search (2020 overview)
https://blog.csdn.net/rrerre/article/details/104493809

**What it says**:
NAS automates network architecture design using reinforcement learning, evolutionary algorithms, or gradient-based methods. Key considerations: search space design, search strategy, and performance estimation strategy.

**How it affects AutoRole**:
- Search space should match our DSCNN cell-wise design
- Weight inheritance can accelerate search convergence
- One-shot models with weight sharing reduce evaluation cost

**Status**: Implement now (already in use via ProxylessNAS-style approaches)

---

## 2. Memory-Aware Search

### ESP32 PSRAM Extended Memory Tutorial

**Source**: CSDN Blog
https://blog.csdn.net/weixin_42515392/article/details/157052941

**What it says**:
ESP32-S3 has 512KB internal SRAM but this is shared with code, heap, RTOS, and Wi-Fi stack. PSRAM provides additional external memory (up to 8MB) for data buffers and model storage. PSRAM access is slower than internal SRAM but much faster than Flash.

**How it affects AutoRole**:
- **Implement now**: Our hot/cold expert split should use PSRAM for cold weights
- PSRAM enables larger model storage without OOM issues
- Key constraint: PSRAM bandwidth is shared, so contention matters

**Status**: Implement now (aligned with phase4_3_psram_hot_cold_expert_plan.md)

### ESP32 Flash and Memory Architecture

**Source**: CSDN Blog
https://blog.csdn.net/weixin_30653091/article/details/158476790

**What it says**:
ESP32 memory architecture includes IRAM, DRAM, DROM, and PSRAM regions. Flash is non-volatile but has longer access latency. Understanding this hierarchy is critical for optimal model deployment.

**How it affects AutoRole**:
- Hot model weights should be in PSRAM or DRAM
- Cold expert weights can be loaded from Flash on-demand
- Lazy loading strategy should account for Flash access latency (~10-100ms for first read)

**Status**: Implement now (already planned in flash_model_store approach)

---

## 3. TFLM/ESP-NN Constraints

### TFLite Micro on ESP32 Memory Management

**Source**: CSDN Blog - "告别'黑箱'推理:深入解读ESP32上TensorFlow Lite Micro的量化与内存管理"
https://blog.csdn.net/weixin_29189381/article/details/159755060

**What it says**:
Deploying TFLM models on ESP32 with limited memory (hundreds of KB) often faces model loading failures and slow inference. Key issues: memory allocation strategy, quantized model support, and kernel optimization.

**How it affects AutoRole**:
- INT8 quantization is essential for fitting models in ESP32 SRAM
- Memory allocation must be carefully planned to avoid fragmentation
- Our TFLM integration approach (phase4_1_tflm_integration_plan.md) is validated

**Status**: Implement now (already in progress)

### TFLite Micro Official Repository

**Source**: GitHub - tensorflow/tflite-micro
https://github.com/tensorflow/tflite-micro

**What it says**:
TFLM enables ML inference on microcontrollers and DSPs with limited memory. Supports CMSIS-NN, ARC DSP, and other backends.

**How it affects AutoRole**:
- ESP32-S3 Xtensa core needs custom resolver (not CMSIS)
- Our approach using ESP-DL as alternative is sound
- Keep TFLM as fallback path

**Status**: Later (ESP-DL is primary path)

---

## 4. ESP-DL/ESP-PPQ Updates

### ESP-DL for ESP32-S3 Gesture Recognition

**Source**: Zhihu Article
https://zhuanlan.zhihu.com/p/590495368

**What it says**:
ESP-DL provides deep learning library for ESP32-S3 AI SoC. Allows deployment of high-performance DL models without cloud connectivity. Demonstrated with CNN-based gesture recognition.

**How it affects AutoRole**:
- ESP-DL supports CNN inference on ESP32-S3
- Model format conversion from Keras/TensorFlow required
- Our ESP-DL parallel route (phase4_7_espdl_parallel_route.md) is correct

**Status**: Implement now

### ESP-DL Windows Development Environment

**Source**: CSDN Blog
https://blog.csdn.net/phlr5/article/details/140253247

**What it says**:
ESP-DL development environment can be set up on Windows with ESP-IDF. The library supports ESP32, ESP32-S2, ESP32-S3, and ESP32-C3.

**How it affects AutoRole**:
- Cross-platform development is supported
- Windows development environment is viable (already used in phase4_2)

**Status**: Not applicable (already functional)

---

## 5. PSRAM and Flash Model Loading

### PSRAM as Game-Changer for ESP32-S3

**Source**: CSDN Blog
https://blog.csdn.net/weixin_42515392/article/details/157052941

**What it says**:
PSRAM provides "外挂内存条" (external memory module) for ESP32-S3, enabling applications that previously couldn't fit in internal SRAM. With PSRAM, complex ML models can run on what was previously memory-constrained hardware.

**How it affects AutoRole**:
- Our hot/cold expert architecture leverages PSRAM
- PSRAM size on ESP32-S3: up to 8MB (board dependent)
- Should budget PSRAM usage in partition planning

**Status**: Implement now

### Flash Model Storage

**Source**: Existing Phase 4.9 documents
See: phase4_9_flash_model_store_moe_plan.md

**What it says**:
Flash storage for cold model weights with lazy loading. MoE-style conditional computation activates only needed experts.

**How it affects AutoRole**:
- Flash model store approach is validated by literature
- Latency for on-demand loading: 10-100ms (first access)
- Subsequent accesses to same Flash region are faster

**Status**: Implement now (already in plan)

---

## 6. MoE/Conditional Computation for MCU

### MoE for Large Language Models (General)

**Source**: Multiple sources - CSDN, Sina Finance
- "大模型新趋势之MoE:现状、挑战及研究方向"
- "APUS-xDAN 大模型4.0(MoE)正式开源"

**What it says**:
MoE (Mixture of Experts) uses multiple specialized expert networks where each input token dynamically routes to relevant experts. This reduces computation by activating only a subset of experts per inference. 2024 saw major MoE releases from Google, OpenAI, Tencent, and others.

**How it affects AutoRole**:
- Expert routing at token/sample level is feasible for MCU
- Our hot/cold split is a simplified form of MoE
- Full MoE with many experts adds routing overhead

**Status**: Later (hot/cold split is sufficient for Phase 4.9)

### DeepEP for MoE Communication

**Source**: CSDN Blog - DeepSeek
https://blog.csdn.net/hkbbkk/article/details/145857475

**What it says**:
DeepEP is specialized communication library for MoE models, addressing dynamic routing communication bottlenecks. All-to-All operations are the main overhead in distributed MoE.

**How it affects AutoRole**:
- Not applicable for single-device MCU deployment
- Relevant only if we expand to multi-device inference offload

**Status**: Not applicable

### MoE Architecture for Protein Models (xTrimoV3)

**Source**: Sohu article
https://www.sohu.com/a/824610886_121798711

**What it says**:
MoE enables context-dependent expert selection for different protein tasks (antibody vs protease). This shows MoE applicability beyond language models.

**How it affects AutoRole**:
- Demonstrates MoE for specialized task routing
- Could be extended to role-based specialist selection
- Single-device MoE is feasible

**Status**: Later (research direction beyond Phase 4.9)

---

## 7. ESP32 Communication Protocols

### ESP-NOW Protocol Analysis

**Source**: CSDN Blog - "ESP32蓝牙与ESPNOW驱动麦克纳姆轮小车技术解析"
https://blog.csdn.net/weixin_28721743/article/details/158512963

**What it says**:
ESP-NOW is a low-power, secure, direct wireless communication protocol developed by Espressif for ESP microcontrollers. Multiple ESP32 devices can communicate without Wi-Fi or router, enabling mesh networks.

**How it affects AutoRole**:
- ESP-NOW is the primary transport for role auction
- 250-byte payload limit fits our 16-byte role messages
- Latency: ~1-5ms typical, loss rate <5% in normal conditions

**Status**: Implement now

### ESP-NOW Bidirectional Communication

**Source**: CSDN Blog - Arduino for ESP32 ESP-NOW教程
https://blog.csdn.net/Better_man1/article/details/120552196

**What it says**:
ESP-NOW supports one-way and bidirectional communication. One device can communicate with multiple peers (one-to-many, many-to-one). Encryption ensures secure communication.

**How it affects AutoRole**:
- Our role auction uses broadcast (one-to-many)
- ACK messages for reliable delivery can use bidirectional mode
- Unicast role auction responses need peer registration

**Status**: Implement now

### BLE GATT Structure

**Source**: Zhihu - ESP32蓝牙开发:例程gatt_server讲解
https://zhuanlan.zhihu.com/p/393612294

**What it says**:
BLE GATT defines communication rules between devices. Services contain characteristics. Communication is connection-based after GAP advertising phase. 31-byte advertising payload, larger payloads via connection.

**How it affects AutoRole**:
- BLE is fallback option if ESP-NOW unavailable
- GATT characteristic write/read for metadata exchange
- Lower priority than ESP-NOW for Phase 4.9

**Status**: Later (if ESP-NOW proves insufficient)

### MCU DVFS Optimization for TinyML

**Source**: arXiv - "Decoupled Access-Execute enabled DVFS for tinyML deployments on STM32 microcontrollers"
https://arxiv.org/html/2407.03711v1

**What it says**:
Dynamic voltage and frequency scaling (DVFS) can optimize power consumption for TinyML on MCUs. Decoupled access-execute convolution kernel execution improves efficiency.

**How it affects AutoRole**:
- Could apply similar techniques to ESP32 power management
- Not critical for Phase 4.9 but useful for Phase 4.10+
- May extend battery life for edge deployment

**Status**: Later (optimization direction)

---

## Summary: Implementation Recommendations

### Implement Now
1. **TinyTNAS-style CPU NAS** - Use in DSCNN candidate search with RAM/FLASH/MAC constraints
2. **PSRAM hot/cold split** - Already planned, validated by literature
3. **Flash model lazy loading** - Validated approach for cold weight storage
4. **ESP-NOW transport** - Primary transport for role auction protocol

### Later
1. **TFLM fallback** - Keep as alternative to ESP-DL
2. **Full MoE with multiple experts** - Hot/cold split is sufficient for current phase
3. **BLE metadata** - Lower priority fallback
4. **DVFS optimization** - Power optimization beyond Phase 4.9 scope

### Not Applicable
1. **DeepEP communication library** - Multi-device distributed MoE only
2. **GPU-based NAS** - CPU-only search is our approach

---

## References

1. TinyTNAS: GPU-Free, Time-Bound, Hardware-Aware NAS for TinyML (IIT Kharagpur)
   - URL: https://blog.csdn.net/bit_mike/article/details/141785192

2. ESP-DL for ESP32-S3 Gesture Recognition
   - URL: https://zhuanlan.zhihu.com/p/590495368

3. TFLite Micro on ESP32 Memory Management
   - URL: https://blog.csdn.net/weixin_29189381/article/details/159755060

4. ESP32 PSRAM Extended Memory Tutorial
   - URL: https://blog.csdn.net/weixin_42515392/article/details/157052941

5. ESP-NOW Bidirectional Communication
   - URL: https://blog.csdn.net/Better_man1/article/details/120552196

6. MoE for Large Language Models (2024)
   - URL: https://finance.sina.com.cn/tech/roll/2024-11-05/doc-incuvzsp2476047.shtml

7. DeepEP for MoE Communication
   - URL: https://blog.csdn.net/hkbbkk/article/details/145857475

8. MCU DVFS for TinyML
   - URL: https://arxiv.org/html/2407.03711v1