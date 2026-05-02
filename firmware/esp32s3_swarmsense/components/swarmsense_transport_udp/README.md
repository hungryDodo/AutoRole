# swarmsense_transport_udp

Wi-Fi UDP transport skeleton for AutoRole.

## Purpose

This component provides a **skeleton / stub implementation** of a Wi-Fi UDP transport for the AutoRole multi-node system. It is intended as a **baseline comparison** against the existing ESP-NOW transport.

**This is NOT yet functional.** Real UDP transport requires Wi-Fi connection infrastructure that is not yet implemented.

## Why UDP as a Baseline?

| Property | ESP-NOW | Wi-Fi UDP |
|----------|---------|-----------|
| **Connection** | Direct device-to-device (no AP) | Requires AP or AP mode |
| **Power draw** | Lower (no association overhead) | Higher (full 802.11 stack) |
| **Latency** | ~1-2 ms | ~5-20 ms |
| **Throughput** | Limited by 2.4 GHz duty cycle | Higher |
| **Setup overhead** | Low (pre-configured peers) | Medium (DHCP, association) |
| **Payload capacity** | 16-250 bytes | Up to 64KB (MTU) |

Wi-Fi UDP represents the "full infrastructure" alternative to ESP-NOW's lightweight direct device approach. Comparing AutoRole router metadata transmission across both protocols helps quantify the power/latency tradeoffs for the multi-node system.

## Router Metadata Payload (12 bytes/node x 3 = 36 bytes total)

AutoRole router metadata per node:
- `timestamp_ms`: 4 bytes
- `seq_id`: 2 bytes
- `node_id`: 1 byte
- `predicted_label`: 1 byte
- `confidence_q`: 2 bytes
- `margin_q`: 2 bytes

**Total: 12 bytes/node x 3 nodes = 36 bytes/round**

This fits comfortably within both ESP-NOW's 250-byte max and Wi-Fi UDP's MTU.

## Implementation Status

| Function | Status | Notes |
|----------|--------|-------|
| `swarmsense_transport_udp_init` | Stub returns `UDP_ERR_NOT_IMPLEMENTED` | Wi-Fi/AP setup not implemented |
| `swarmsense_transport_udp_send` | Stub returns `UDP_ERR_NOT_IMPLEMENTED` | Socket send not implemented |
| `swarmsense_transport_udp_recv` | Stub returns `UDP_ERR_NOT_IMPLEMENTED` | Socket recv not implemented |
| `swarmsense_transport_udp_deinit` | Stub returns `UDP_ERR_NOT_IMPLEMENTED` | Cleanup not implemented |

## To Implement Real UDP

1. Initialize NVS flash
2. Initialize Wi-Fi in station mode and connect to an AP
3. Wait for DHCP (or use static IP)
4. Create UDP socket with `lwIP` / `esp_netif`
5. Configure destination IP/port (gateway address)
6. Send/receive using `sendto()` / `recvfrom()`

## Power Considerations

Wi-Fi UDP has significantly higher power draw than ESP-NOW:

| Mode | Current (ESP32-S3) | Notes |
|------|-------------------|-------|
| ESP-NOW TX | ~120-150 mA | +10 dBm, short range |
| Wi-Fi TX (+20 dBm) | ~280 mA | 802.11b/g/n TX |
| Wi-Fi RX | ~100 mA | 802.11b/g/n RX |
| Modem-sleep (DTIM=3) | ~5-8 mA | Wi-Fi connected, power save |

For the 36-byte router metadata payload, ESP-NOW is expected to be significantly more energy-efficient per packet, despite lower throughput.

## References

- [ESP-IDF Wi-Fi Guide](https://docs.espressif.com/projects/esp-idf/en/latest/esp32s3/api-guides/wifi.html)
- [ESP-IDF UDP Socket Example](https://github.com/espressif/esp-idf/tree/master/examples/protocols/sockets/udp_client)
- [Phase 4.0b Energy Literature](/docs/planning/phase4_0b_energy_literature.md)
