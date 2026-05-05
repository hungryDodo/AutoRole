# Phase 4.16m Smallest Next Action

COM11 is a second ESP32-S3 (VID:303A PID:1001). If accessible, it COULD potentially serve as a USB-UART bridge:
1. Configure second ESP32-S3 as a serial passthrough (TX->GPIO to adapter TX, RX->GPIO to adapter RX).
2. Wire second-board GPIO18(TX) -> target ESP32 GPIO18(RX).
3. Wire second-board GPIO17(RX) <- target ESP32 GPIO17(TX).
4. Wire GND <-> GND.

Alternatively, acquire a dedicated 3.3V USB-UART adapter (CH340/CP2102/FTDI).
