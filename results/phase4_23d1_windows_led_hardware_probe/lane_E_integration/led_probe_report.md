# Phase 4.23D1 LED Hardware Probe

## Required conclusion:
- IDLE_LED_WHITE hardware-valid: YES
- IDLE_LED_OFF hardware-valid: YES
- Working GPIO: 38
- Driver: led_strip (WS2812 via RMT)
- Whether LED comparison can be measured by PPK2: YES

## Evidence:
- LED_HW_INIT gpio=38 driver=led_strip brightness=64
- IDLE_LED_WHITE: LED_STATE=white, led_white() called, no FAIL markers
- IDLE_LED_OFF: LED_STATE=off, led_off() called, no FAIL markers
- LED demo skipped for power measurement modes
- No ESP_NOW, no CW_GOSSIP, no MODEL_PROFILER_RESULT, no UART_TASK_START

## Fixes applied:
1. Added led_white() call in IDLE_LED_WHITE power mode block
2. Added led_off() call in IDLE_LED_OFF power mode block
3. Added LED_HW_INIT log after LED init
4. Guarded LED demo to skip for IDLE_LED_OFF/IDLE_LED_RED/IDLE_LED_WHITE
5. Removed unconditional swarmsense_status_led_set_state(STATE_IDLE) after demo
