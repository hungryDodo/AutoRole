# Lane B Bridge Firmware

Status: PASS

Build OK: True — ESP32-S3 UART bridge firmware compiled successfully at C:\tmp\esp_bridge.
Binary: esp32s3_uart_bridge.bin
Bootloader: bootloader.bin
Partition table: partition-table.bin

Bridge uses:
- UART1 with GPIO17(TX)/18(RX) at 921600 baud
- USB-Serial-JTAG for host communication (COM11)
- Bytes from USB stdin → UART1 TX
- Bytes from UART1 RX → USB stdout

Flash command (when COM11 available and lock acquired):
  idf.py -B build_bridge -p COM11 flash

PASS means bridge firmware compiles. Real-node evidence still requires Lane E real UART smoke.
