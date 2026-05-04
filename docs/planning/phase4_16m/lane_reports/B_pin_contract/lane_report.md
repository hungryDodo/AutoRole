# Lane B Pin Contract

Status: PASS

Authoritative contract for this batch (from Kconfig defaults + Phase 4.16l evidence):
- ESP UART port: UART1
- ESP RX GPIO: GPIO18
- ESP TX GPIO: GPIO17
- Baud: 921600

Wiring:
- Adapter TX -> ESP32 GPIO18
- Adapter RX <- ESP32 GPIO17
- Adapter GND <-> ESP32 GND

Legacy GPIO43/44 mentions present: false (only in historical 4.16j docs, not in current code)

Source confirmation:
- firmware/esp32s3_swarmsense/main/Kconfig.projbuild:71-89 — defaults RX=18, TX=17
- firmware/esp32s3_swarmsense/components/swarmsense_sensor_input/swarmsense_sensor_input.c:19-21 — uses CONFIG_AUTOROE_UART_RX_GPIO/TX_GPIO
- docs/planning/phase4_16l_windows_uart_hw_results.md:23-25 — authoritative pin contract

PASS: RX/TX identified and wiring instructions generated.
