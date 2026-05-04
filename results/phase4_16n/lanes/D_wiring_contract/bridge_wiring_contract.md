# Phase 4.16n ESP32-S3 Bridge Wiring Contract

Target board:
- USB/JTAG COM8
- Target UART1 RX = GPIO18
- Target UART1 TX = GPIO17
- Baud = 921600

Bridge board:
- USB/JTAG COM11
- Bridge UART1 TX = GPIO17
- Bridge UART1 RX = GPIO18
- Baud = 921600

Wiring:
- Bridge GPIO17 TX -> Target GPIO18 RX
- Bridge GPIO18 RX <- Target GPIO17 TX
- Bridge GND <-> Target GND

Do not connect 5V to ESP32 GPIO.
This is not loopback: target and bridge are two physical boards.

Evidence required for PASS:
- Target monitor on COM8 shows UART_CRC_OK
- Target monitor on COM8 shows UART_COPY_TO_TENSOR_OK
- Target monitor on COM8 shows UART_INVOKE_DONE
- Host injector through COM11 captures invoke_us or target monitor captures invoke_us
