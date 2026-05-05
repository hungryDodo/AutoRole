# Lane C Build Matrix Results

## Build 1: Default
Result: FAIL
Error: 'CONFIG_AUTOROE_UART_RX_GPIO' undeclared (first use in this function); did you mean 'CONFIG_AUTOROE_STATUS_LED_GPIO'?
Error: 'CONFIG_AUTOROE_UART_TX_GPIO' undeclared (first use in this function); did you mean 'CONFIG_AUTOROE_STATUS_LED_GPIO'?
Error: 'CONFIG_AUTOROE_UART_BAUD' undeclared (first use in this function); did you mean 'CONFIG_AUTOROE_NODE_ID'?
Root cause: swarmsense_sensor_input.c uses CONFIG_AUTOROE_UART_* macros which are not defined in Kconfig (no Kconfig.projbuild in the sensor_input component). All builds fail at the same link step.

## Build 2: CW-Gossip (NAS+ESP-NOW)
Result: FAIL
Error: Same as Build 1 - identical failure at swarmsense_sensor_input.c compilation.
cmake vars: -DAUTOROE_MODEL_PROFILER_MODEL=NAS_CNN1D_32_2_5_INT8 -DAUTOROE_TRANSPORT=ESPNOW

## Build 3: UART backend
Result: FAIL
Error: Same as Build 1 - identical failure at swarmsense_sensor_input.c compilation.
cmake vars: -DAUTOROE_INPUT_BACKEND=UART -DAUTOROE_UART_BAUD=921600