# Lane A Wiring Confirmation
Status: HARDWARE_WIRING_BLOCKED
No real UART E2E should be attempted unless the required jumpers are physically connected.
Required:
- Bridge GPIO17 -> Target GPIO18
- Bridge GPIO18 <- Target GPIO17
- GND <-> GND
