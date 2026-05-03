# Server vs Board Gap Analysis

| Metric | Simulation | Real Board | Risk |
|--------|------------|------------|------|
| Gossip convergence rounds | 4-6 | Unknown (WiFi latency) | Medium |
| Role switch latency | <5ms (est) | Unmeasured | High |
| PSRAM latency penalty | 3-4× (est) | Unmeasured | Medium |
| Backbone+head inference | ~38ms (CNN1D_SMALL) | ~38ms (known) | Low |
| CW-Gossip packet loss robustness | 20% loss → 66.7% F1 | Unmeasured | High |

Note key differences:
- Server uses float32 PyTorch; board uses INT8 TFLite
- Server simulates float16 quantization; real messages use float16 encoding
- Server uses synthetic PAMAP2 data; board needs real sensor input

For each HIGH risk item, what is needed to de-risk?