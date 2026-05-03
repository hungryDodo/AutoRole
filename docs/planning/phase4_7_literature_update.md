# Phase 4.7 Literature Update: TinyML NAS, MCU Inference, and Communication

**Date:** 2026-05-02
**Branch:** nightly/phase4.7-autonomy
**Purpose:** Research latest findings (2024-2026) on NAS, MCU inference, memory optimization, PSRAM offloading, MoE, and ESP32 communication for AutoRole project.

---

## 1. TinyML NAS / Memory-Aware NAS for Microcontrollers

### Key Findings

**TinyTNAS (2024):** A hardware-aware multi-objective NAS tool for TinyML time series classification that runs on CPU without GPU dependency. Users can define RAM, FLASH, and MAC operation constraints to discover optimal architectures within those parameters. Supports time-constrained searches.

Source: https://blog.csdn.net/bit_mike/article/details/141785192

**TinyNAS (Alibaba DAMO, 2024):** An efficient NAS method from Alibaba's TinyML team that can design network architectures within 30 minutes on CPU devices for different budget requirements. Integrates multiple NAS techniques including entropy-based (DeepMAD), gradient-based (Zen-NAS), and joint quantization-architecture search. Used in object detection and action recognition.

Source: https://blog.csdn.net/gitblog_00003/article/details/136541975

**General NAS Trends (2025):** ICML 2025 saw "Agentic Supernet" approaches where NAS supernet思想 is applied to agent domains, dynamically pruning subnetworks based on task difficulty. This suggests future NAS will dynamically adapt architectures at runtime.

Source: https://so.html5.qq.com/page/real/search_news?docid=70000021_5756856396070652

### AutoRole Implications

**IMPLEMENT NOW:**
- Use TinyTNAS-style constraint-driven search for DSCNN architecture optimization on ESP32
- Define RAM budget (~50KB tensor arena), FLASH (~512KB model), and MAC constraints upfront
- Pre-quantization search (INT8-aware) to avoid post-hoc accuracy degradation

**FUTURE WORK:**
- Investigate dynamic NAS that can adapt model depth/width based on operating mode (sleep/wake/role switching)
- Explore supernet approaches for multi-expert routing where architecture itself is the MoE decision boundary

---

## 2. MCU Inference Memory Optimization (TFLM, ESP-NN, ESP-DL)

### Key Findings

**TFLM Memory Architecture (2026):** TFLM uses a three-layer memory structure: persistent memory (model lifetime variables), temporary memory (operator intermediate results), and scratch buffers (operator-specific workspaces). Memory复用 via greedy algorithm is standard. Tensor arena sizing is critical - too small causes crashes, too large wastes RAM.

Source: https://blog.csdn.net/weixin_29062613/article/details/159271063

**TFLM Ongoing Development:** The edgeimpulse/tflite-micro repository shows active maintenance (1070+ commits). ESP32 is officially supported but requires careful memory configuration. Recent commits focus on bug fixes and expanded operator support.

Source: https://github.com/edgeimpulse/tflite-micro

**ESP-NN Integration:** TFLM supports ESP-NN as a backend acceleration option. The `esp32s3` target is in the official support table. INT8 quantization is supported but requires careful verification per-operator.

Source: https://github.com/tfzone/tflite-micro

### AutoRole Implications

**IMPLEMENT NOW:**
- Continue using TFLM with ESP-NN backend for DSCNN inference on ESP32-S3
- Implement tensor arena profiling to find minimum viable size for our DSCNN models
- Use greedy allocation for arena to maximize usable memory

**FUTURE WORK:**
- Benchmark TFLM vs ESP-DL for our specific op set (Conv2D, DepthwiseConv2D, FullyConnected)
- Consider custom operator kernels for frequently-called layers (first Conv2D in DSCNN)

---

## 3. ESP-DL / ESP-PPQ Current Status

### Key Findings

**ESP-DL Status (2023-2024):** Espressif's ESP-DL framework is confirmed available for ESP32-S3 deployment of AI deep learning models. The framework can be used within ESP-IDF for model deployment. However, supported operations are primarily CNN/linear layers - no RNN/LSTM support.

Source: https://so.html5.qq.com/page/real/search_news?docid=70000021_0336571810e18452

**ESP-DL Operations:** Documentation shows ESP-DL supports common deep learning layers but operator coverage is limited compared to TFLM. For DSCNN (1D convolutions), compatibility needs verification since most ESP-DL examples target 2D image processing.

Source: https://docs.espressif.com/projects/esp-idf/

**Previous Phase 4.3 Analysis:** Our earlier ESP-DL/ESP-PPQ feasibility study concluded that TFLM is more suitable for DSCNN due to better operator coverage and established ESP-NN integration.

### AutoRole Implications

**IMPLEMENT NOW:**
- Continue with TFLM + ESP-NN for DSCNN inference (not ESP-DL)
- Cross-reference with our Phase 4.3 ESP-DL feasibility doc which reached same conclusion

**FUTURE WORK:**
- Revisit ESP-DL if future models use supported ops (Conv2D, Dense) and we need hardware acceleration
- Monitor ESP-PPQ (post-processing quantization) for potential energy savings on ESP32-S3

---

## 4. PSRAM Utilization for MCU ML Offloading

### Key Findings

**HIMEM_Controller for ESP32-CAM (2026):** A specialized library for managing PSRAM above 4MB addressable limit on ESP32 series. Designed for real-time image processing pipelines where data must be streamed in/out of PSRAM in chunks. Uses banking mechanism to map 4MB windows.

Source: https://blog.csdn.net/weixin_35706067/article/details/159866357

**ESP32 PSRAM Configuration:** PSRAM can be configured in OCT or QUAD mode depending on chip version. ESP32-S3 with Octal SPI PSRAM supports higher bandwidth. Configuration requires sdkconfig adjustments and careful memory mapping.

Source: https://blog.csdn.net/zhujunwddp/article/details/137568233

**PSRAM for BLE + ML:** When using NimBLE with ML workloads on ESP32-S3, PSRAM can offload buffers to free internal SRAM. Menuconfig option `CONFIG_BT_NIMBLE_MEM_ALLOC` enables external PSRAM for BLE allocator.

Source: https://blog.csdn.net/MyLovelyJay/article/details/135107904

### AutoRole Implications

**IMPLEMENT NOW:**
- Use PSRAM for inference input/output buffers, keeping tensor arena in internal SRAM
- Configure `CONFIG_BT_NIMBLE_MEM_ALLOC` to PSRAM when running BLE + inference concurrently
- Consider PSRAM for storing multiple model variants (hot/cold experts from Phase 4.3 PSRAM plan)

**FUTURE WORK:**
- Implement HIMEM-style banking if we need to store >4MB model weights in PSRAM
- Investigate PSRAM as working memory for FFT operations (role classification feature extraction)

---

## 5. Conditional Computation / MoE Ideas for MCU

### Key Findings

**MoLE (Mixture of Lookup Experts) - ICML 2025 Oral:** A new MoE architecture where experts are FFN layers converted to lookup tables (LUTs) during inference. Enables storing expert outputs on storage devices instead of computing them. Reduces VRAM and communication overhead significantly.

Source: https://github.com/JieShibo/MoLE
Source: https://blog.csdn.net/weixin_46739757/article/details/146479096

**Classic MoE for Edge:** MoE works by activating only a subset of experts (top-k selection, typically k=1 or k=2) per input. For MCU, this means only executing "relevant" expert paths rather than full model. Router is a lightweight linear layer.

Source: https://blog.csdn.net/keeppractice/article/details/145503224

**MoE Training Efficiency:** MoE enables training trillion-parameter models by only activating part of the network. For inference, sparse activation means computational savings if routing decisions are efficient.

Source: https://zhuanlan.zhihu.com/p/572599101

### AutoRole Implications

**IMPLEMENT NOW:**
- Our "role selection" is already a form of MoE routing - different models for different contexts
- Implement lightweight role router as 2-layer MLP (input features -> role logits -> softmax -> select)
- Explore "role specialization" where each expert handles specific sensor combinations or time windows

**FUTURE WORK:**
- Evaluate MoLE-style lookup tables if PSRAM is large enough - pre-compute expert outputs for common inputs
- Investigate sparse expert activation patterns from logs (which roles activate together?)
- Consider hierarchical MoE: coarse role selection -> fine-grained activity classification

---

## 6. ESP-NOW vs Wi-Fi UDP vs BLE/NimBLE for ESP32 Metadata Exchange

### Key Findings

**ESP-NOW Capabilities (2024):** Short-range wireless protocol for ESP series without WiFi router. Supports encrypted/unencrypted unicast, max 250-byte payload per packet. Latency is very low since no connection handshake required. Limited to ~20 paired devices.

Source: https://zhuanlan.zhihu.com/p/344109867
Source: https://blog.csdn.net/weixin_46155589/article/details/134115637

**ESP-NOW Range/Latency:** Used in ESP32 intercom projects with 120m range in open field. Half-duplex voice transmission achieved. Good for periodic metadata exchange, not continuous streaming.

Source: https://www.bilibili.com/video/BV1gk4Rz4ENs/

**NimBLE on ESP32:** NimBLE is Espressif's split-host BLE stack (controller on chip, host can be separate). Lower RAM footprint than Bluedroid. Supports BLE 5.0 features but limited to ~2 Mbps theoretical. For metadata: connection latency ~100ms, data rate adequate for infrequent updates.

Source: https://blog.csdn.net/hzlarm/article/details/114665267

**WiFi UDP:** Higher throughput than ESP-NOW or BLE, but higher power consumption. Requires WiFi infrastructure or self-organized mesh. Best for larger payloads (model weights, bulk sensor data).

Source: https://docs.espressif.com/projects/esp-idf/

### Decision Matrix

| Protocol | Payload Limit | Latency | Power | Best For |
|----------|--------------|---------|-------|----------|
| ESP-NOW | 250 bytes | <10ms | Very Low | Role announcements, node heartbeat, small metadata |
| BLE/NimBLE | ~500 bytes | ~100ms | Low | Cross-floor communication, mobile gateway, rare exchanges |
| WiFi UDP | ~1400 bytes | ~5ms | High | Bulk data sync, firmware updates, streaming |

### AutoRole Implications

**IMPLEMENT NOW:**
- Use ESP-NOW for in-swarm role negotiation and heartbeat (low latency, minimal power)
- Reserve BLE for gateway communication or cross-floor role handoff
- WiFi UDP only if we need to sync large model partitions between nodes

**FUTURE WORK:**
- Implement adaptive protocol selection based on payload size and urgency
- Consider ESP-NOW for expert activation signals (which role should activate?)
- Investigate NimBLE extended advertising for longer-range metadata exchange

---

## Summary: Actionable Insights for Phase 4.7

### Implement Now (High Confidence)

1. **Memory-aware NAS:** Define RAM/FLASH/MAC constraints before architecture search; pre-quantization search
2. **TFLM + ESP-NN:** Continue with this stack for DSCNN inference; profile tensor arena precisely
3. **PSRAM for buffers:** Use external PSRAM for inference I/O; enable PSRAM for BLE when concurrent
4. **MoE-inspired role routing:** Lightweight 2-layer MLP router for role selection based on context features
5. **ESP-NOW for swarm communication:** Role announcements, heartbeats, small metadata in <250 bytes

### Future Work (Lower Priority / Needs Investigation)

1. **Dynamic NAS:** Adaptive architecture based on operating mode
2. **MoLE lookup tables:** Pre-compute expert outputs in PSRAM for common inputs
3. **HIMEM for large models:** Banked PSRAM access for models >4MB
4. **ESP-DL hardware acceleration:** Revisit if operator support expands for 1D convolutions
5. **Protocol auto-selection:** Runtime decision based on payload/urgency

---

## References

- TinyTNAS: https://blog.csdn.net/bit_mike/article/details/141785192
- TinyNAS Alibaba: https://blog.csdn.net/gitblog_00003/article/details/136541975
- ICML 2025 Agentic Supernet: https://so.html5.qq.com/page/real/search_news?docid=70000021_5756856396070652
- TFLM Memory Architecture: https://blog.csdn.net/weixin_29062613/article/details/159271063
- TFLM GitHub: https://github.com/edgeimpulse/tflite-micro
- ESP-DL Status: https://so.html5.qq.com/page/real/search_news?docid=70000021_0336571810e18452
- HIMEM Controller: https://blog.csdn.net/weixin_35706067/article/details/159866357
- MoLE GitHub: https://github.com/JieShibo/MoLE
- MoLE Explanation: https://blog.csdn.net/weixin_46739757/article/details/146479096
- ESP-NOW Overview: https://zhuanlan.zhihu.com/p/344109867
- NimBLE ESP32: https://blog.csdn.net/hzlarm/article/details/114665267