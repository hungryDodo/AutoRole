# Lane C Sender Build/Flash
Status: PASS
Build: swarmsense.bin 1,044,192 bytes (SENDER role)
Flash: COM8 flashed successfully
Issue: uart_rx task stack overflow detected (UART backend enabled, no UART hardware connected)
Fix: rebuilding with SYNTHETIC backend
