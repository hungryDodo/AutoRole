# Phase 4.12: CNN1D_SMALL_INT8 Windows Board Production Runbook

## Candidate Summary
- **Model**: CNN1D_SMALL_INT8
- **Latency**: 38,615 us
- **Arena**: 64KB
- **Val F1 (subject-disjoint)**: ~0.41 (subject 108 LOSO)
- **Status**: PRODUCTION DEFAULT

## Build Commands

### 1. Export quantized model
```bash
python -m swarm_sense.export.model.export_cnn1d_small_int8 \
  --input swarm_sense/models/cnn1d_small_int8.pt \
  --output swarm_sense/export/model/cnn1d_small_int8.tflite
```

### 2. Build ESP32 firmware
```bash
cd firmware
idf.py set-target esp32s3
idf.py build
```

### 3. Flash to board
```bash
idf.py -p COM3 flash monitor
```

## Expected Output Fields

### Profiler Output
- `inference_time_us`: ~38,615 us
- `arena_used_kb`: < 64 KB
- `peak_memory_kb`: < 64 KB

### Metadata (after inference)
- `label`: predicted activity class (1-12)
- `confidence`: softmax confidence (0-1)
- `margin`: difference between top2 probabilities

### Role Message (31B gossip)
- Encoded as: [role_id(1B)][label(1B)][confidence(1B)][margin(1B)][reserved(27B)]
- Total: 31 bytes

## Monitoring Expected Logs

```
I (1234) CNN1D_INFER: inference_time_us=38615 arena_kb=62
I (1235) CNN1D_INFER: label=5 confidence=0.92 margin=0.31
I (1236) ROLE: state=GENERAL candidate=cnn1d_small
```

## Data Injection (Next Phase)
- Real PAMAP2 sensor data via UART
- Expected latency increase: < 5%
- Verify accuracy on real sensor data matches test F1 ~0.41

## Blockers
- None identified for CNN1D_SMALL production path
- Domain shift / val split issue does not affect already-deployed models

## Next: Phase 4.13 Real Sensor Data Injection
After firmware is stable, inject real PAMAP2 sensor data via UART to verify accuracy.