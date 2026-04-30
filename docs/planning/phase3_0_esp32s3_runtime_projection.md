# Phase 3.0: ESP32-S3 Dual-Core Runtime Projection

**Router**: margin_router_v2_t0.3
**Deployment**: 3-node body area network (wrist, chest, ankle)
**Date**: 2026-04-28

---

## 1. Core Assignment

**Note:** Final task affinity (which core runs which task) requires empirical profiling with `esp_ipc_call_holding()` and `esp_ipc_release()` or FreeRTOS `vTaskCoreAffinitySet()`. The assignment here is a starting point based on cache behavior; verify with esp_timer benchmarks.

```
CPU0 (PRO_CPU):
  - Sensor sampling (I2C/I2S)
  - Window buffer management
  - TinyML inference (TFLM or ESP-NN)
  - Logit extraction + softmax

CPU1 (APP_CPU):
  - ESP-NOW or WiFi mesh TX/RX
  - Message queue management
  - Router decision (margin_router_v2)
  - Reliability table updates
  - HMAC/checksum (placeholder)
```

---

## 2. FreeRTOS Task Sketch

```c
// === CPU0 (PRO_CPU) ===

// sensor_task: reads I2C at 50Hz, fills circular buffer
void sensor_task(void *pvParameters) {
    const int SAMPLE_RATE_HZ = 50;
    const int WINDOW_SIZE = 500;
    static float circular_buffer[WINDOW_SIZE][MAX_CHANNELS];
    static int write_idx = 0;

    while (1) {
        // Read all channels for this node
        read_i2c_channels(circular_buffer[write_idx]);
        write_idx = (write_idx + 1) % WINDOW_SIZE;

        // Check if window is full
        if (write_idx == 0) {
            // Signal inference task that window is ready
            xSemaphoreGive(window_full_sem);
        }

        vTaskDelay(pdMS_TO_TICKS(20)); // 50Hz = 20ms period
    }
}

// inference_task: triggers every 500 samples, runs TFLM inference
void inference_task(void *pvParameters) {
    float window_buffer[500][MAX_CHANNELS]; // local copy

    while (1) {
        xSemaphoreTake(window_full_sem, portMAX_DELAY);

        // Copy circular buffer to local window
        memcpy(window_buffer, circular_buffer, sizeof(window_buffer));

        // Run TFLM inference
        inference_result_t result = run_tflm_inference(window_buffer);

        // Send logits to CPU1 via queue
        xQueueSend(inference_to_router_queue, &result, 0);
    }
}

// === CPU1 (APP_CPU) ===

// comm_rx_task: receives metadata from other nodes
void comm_rx_task(void *pvParameters) {
    router_msg_t msg;

    while (1) {
        if (esp_now_recv(&msg) == ESP_OK) {
            xQueueSend(rx_queue, &msg, 0);
        }
        vTaskDelay(pdMS_TO_TICKS(1));
    }
}

// router_task: computes margin, selects specialist
void router_task(void *pvParameters) {
    inference_result_t local_result;
    router_msg_t remote_results[2]; // from other 2 nodes
    int remote_count = 0;

    while (1) {
        // Collect local inference result
        if (xQueueReceive(inference_to_router_queue, &local_result, pdMS_TO_TICKS(100)) == pdTRUE) {
            // Collect remote results
            while (remote_count < 2 &&
                   xQueueReceive(rx_queue, &remote_results[remote_count], 0) == pdTRUE) {
                remote_count++;
            }

            // Wait for all 3 nodes' results (with timeout)
            if (remote_count == 2) {
                // margin_router_v2 logic
                int selected_node = margin_router_v2(
                    local_result, remote_results[0], remote_results[1]
                );

                // Send decision to Core 1
                router_decision_t decision = {
                    .selected_node_id = selected_node,
                    .final_prediction = (selected_node == THIS_NODE_ID)
                        ? local_result.predicted_class
                        : remote_results[selected_node].predicted_class
                };
                xQueueSend(router_to_inference_queue, &decision, 0);

                remote_count = 0;
            }
        }
    }
}

// comm_tx_task: broadcasts own node's metadata
void comm_tx_task(void *pvParameters) {
    inference_result_t latest_result;

    while (1) {
        if (xQueueReceive(inference_to_router_queue, &latest_result, portMAX_DELAY) == pdTRUE) {
            router_msg_t msg = {
                .node_id = THIS_NODE_ID,
                .predicted_class = latest_result.predicted_class,
                .confidence = latest_result.confidence,
                .margin = latest_result.margin,
                .window_id = latest_result.window_id
            };
            esp_now_broadcast(&msg);
        }
    }
}

// monitor_task: logs decision, updates reliability table
void monitor_task(void *pvParameters) {
    router_decision_t decision;

    while (1) {
        if (xQueueReceive(router_to_inference_queue, &decision, portMAX_DELAY) == pdTRUE) {
            // Log decision for post-hoc analysis
            log_decision(decision);

            // Reliability table update (optional, requires ground truth)
            // update_reliability_table(decision);
        }
    }
}
```

---

## 3. Ring Buffer / Queue Design

```
Queue1 (Core1→Core0): inference results
  - node_id (uint8)
  - logits (int16[13])  // quantized softmax logits
  - confidence (int16)   // quantized max prob
  - margin (int16)       // quantized margin
  - window_id (uint16)
  Queue depth: 3

Queue2 (Core0→Core0): received messages
  - router_msg_t from other nodes
  Queue depth: 9 (3 nodes × 3 windows in flight)

Queue3 (Core0→Core1): router decision
  - selected_node_id
  - final_prediction
  Queue depth: 1
```

### Message Structure (router_msg_t)

```c
typedef struct {
    uint8_t node_id;          // 0=wrist, 1=chest, 2=ankle
    uint8_t predicted_class;  // 0-12 (MHEALTH activity)
    int16_t confidence;       // quantized max probability
    int16_t margin;           // quantized margin (logit_max - logit_second)
    uint16_t window_id;       // monotonically increasing
    uint8_t hmac[4];          // placeholder for integrity
} router_msg_t;
// Total: 1 + 1 + 2 + 2 + 2 + 4 = 12 bytes per message
```

---

## 4. Timing Model

For a 10s window at 50Hz (500 samples):

```
Window collection:     500 samples × 20ms = 10,000ms  [10s real-time]
Inference latency:     ~50-200ms (TFLM on ESP32-S3, estimate)
Router latency:        <1ms (simple margin compare)
Communication:         ESP-NOW ~1-3ms per message, 3 nodes × 2 rounds = ~18ms total
Slack time:            10s - 10s collection - 200ms inference - 20ms comm = idle
Duty cycle:            (200ms + 20ms) / 10000ms = 2.2% (very low!)
```

### Per-Window Timeline

```
T=0:        Start collecting samples
T=10s:      Window full, trigger inference
T=10.05s:   Inference complete (50ms case)
T=10.05s:   Broadcast metadata to other nodes
T=10.07s:   Receive metadata from other 2 nodes (2ms round trip)
T=10.07s:   Router computes margin, selects specialist
T=10.07s:   Final prediction available
T=10.1s:    Next window collection begins
```

### Communication Rounds

```
Round 1: Node broadcasts metadata (1-3ms)
Round 2: Node receives metadata from other 2 nodes (1-3ms)
Total per window: ~6ms worst case
```

---

## 5. Memory Layout

```
Tensor Arena (TFLM):    ~40-60KB (DS-CNN small)
Node reliability table: 13 classes × 3 nodes × 2 bytes = 78 bytes
Message buffers:        3 × 12 bytes = 36 bytes
Queue structures:       ~200 bytes
Stack (Core 1):         ~4KB
Stack (Core 0):         ~4KB
Heap (remaining):       ~100KB
Total SRAM usage:        ~150-200KB (ESP32-S3 has 512KB)
```

### Detailed Memory Breakdown

| Component              | Size (KB) | Notes                           |
|------------------------|-----------|----------------------------------|
| Tensor Arena           | 40-60     | DS-CNN small model               |
| Model weights (flash)  | ~200-500  | Not in SRAM, XIP from flash      |
| Circular buffer (x3)   | 3 × 40    | 500 samples × 15 channels × 4B  |
| Queue1                 | ~100      | 3 items × inference_result_t   |
| Queue2                 | ~108      | 9 items × router_msg_t         |
| Queue3                 | ~12       | 1 item × router_decision_t     |
| Reliability table      | 0.08      | 13 × 3 × 2 bytes                |
| Stacks (combined)      | 8         | 4KB per core                    |
| BSS (static vars)     | ~2        | Various data structures         |
| **Total SRAM**         | **~220**  | Well within 512KB               |

### Channel Count by Node

| Node    | Channels |
|---------|----------|
| Wrist   | 15       |
| Chest   | 3        |
| Ankle   | 9        |

---

## 6. What Requires Real Board Measurement

| Item                          | Method        | Priority |
|-------------------------------|---------------|----------|
| TFLM inference latency DS-CNN | Benchmark     | [MUST MEASURE] |
| ESP-NOW TX/RX latency         | Benchmark     | [MUST MEASURE] |
| Heap/arena usage during inf.  | heap_caps     | [MUST MEASURE] |
| Queue ISR overhead             | Trace         | [CAN ESTIMATE] |
| Dual-core scheduling overhead  | Trace         | [CAN ESTIMATE] |
| I2C read latency per sample   | Oscilloscope  | [CAN ESTIMATE] |
| Power consumption per window   | multimeter    | [CAN ESTIMATE] |

### Measurement Protocol

1. **Inference Latency**: Run 100 inferences, record min/max/avg using `esp_timer_get_time()`
2. **ESP-NOW Latency**: Send 1000 pings between 2 nodes, measure round-trip time
3. **Heap Usage**: Call `heap_caps_print(MALLOC_CAP_8BIT)` before/after inference setup
4. **Queue Overhead**: Use `xPortGetCoreID()` and trace analysis

---

## 7. Reliability Table Update

Since per-class reliability is expensive to update (requires ground truth), the runtime should:

- **Initialize** with validation-set reliability table (from host)
- **Optionally update online** using sliding window of correct predictions
- **For margin_router_v2**: reliability table NOT used (only margin threshold)

### Initialization

```c
// reliability_table[node_id][class_id] = float [0.0, 1.0]
// Loaded from host via UART or stored in flash at provisioning time

const float init_reliability[3][13] = {
    // Wrist (node 0) - fill from validation results
    {0.95, 0.87, ...},  // per-class F1 or accuracy
    // Chest (node 1)
    {0.78, 0.92, ...},
    // Ankle (node 2)
    {0.82, 0.88, ...}
};
```

### Online Update (Optional)

```c
// Only if ground truth is available (e.g., via user feedback or oracle)
void update_reliability(uint8_t node_id, uint8_t class_id, bool correct) {
    float alpha = 0.1; // learning rate
    if (correct) {
        reliability[node_id][class_id] += alpha * (1.0 - reliability[node_id][class_id]);
    } else {
        reliability[node_id][class_id] -= alpha * reliability[node_id][class_id];
    }
}
```

### margin_router_v2 Behavior

`margin_router_v2` does NOT consult the reliability table. It relies solely on:

1. Computed margin (confidence difference between top-2 classes)
2. Margin threshold (t0.3 = 0.3 in normalized space)
3. Specialist selection: node with highest margin wins

This simplifies implementation and avoids the need for ground truth.

---

## 8. Summary

The ESP32-S3 dual-core design provides clean separation:

- **Core 1** handles time-critical sensor/inference pipeline
- **Core 0** handles inter-node communication and routing

With 512KB SRAM and ~220KB usage, there is ample headroom for:
- Larger models (DS-CNN medium/large)
- Additional queue depths
- Debug logging buffers

The low duty cycle (~2.2%) suggests power optimization opportunities:
- Deep sleep between windows
- Batch communication at window boundaries
- Dynamic frequency scaling

---

## Appendix: Node Configuration

| Parameter         | Value                    |
|-------------------|--------------------------|
| Sample rate       | 50 Hz                    |
| Window size       | 500 samples (10s)        |
| Activity classes  | 13 (MHEALTH dataset)    |
| Wrist channels    | 15 (6 IMU + 9 auxiliary)|
| Chest channels    | 3 (minimal IMU)         |
| Ankle channels    | 9 (full IMU)            |
| Router variant    | margin_router_v2_t0.3   |
| Margin threshold  | 0.3 (normalized)        |
