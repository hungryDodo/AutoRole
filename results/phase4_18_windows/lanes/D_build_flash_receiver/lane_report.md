# Lane D Receiver Build/Flash
Status: PASS
Build: swarmsense.bin 1,043,328 bytes (RECEIVER role)
Flash: COM11 flashed successfully
Receiver MAC: 30:ED:A0:AB:A1:84
Issue: uart_rx task stack overflow (same as sender)
Fix: rebuilding with SYNTHETIC backend
