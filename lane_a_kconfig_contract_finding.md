# Lane A Kconfig Contract Finding: CONFIG_AUTOROE_UART_BAUD

## Problem

`sensor_input.c` line 21 unconditionally references `CONFIG_AUTOROE_UART_BAUD`:

```c
#define UART_BAUD    CONFIG_AUTOROE_UART_BAUD
```

However, `CONFIG_AUTOROE_UART_BAUD` is only defined in `Kconfig.projbuild` when `AUTOROE_INPUT_BACKEND_UART=y`:

```kconfig
config AUTOROE_UART_BAUD
    int "UART baud rate"
    range 9600 3000000
    default 921600
    depends on AUTOROE_INPUT_BACKEND_UART
```

When a build configuration does NOT select the UART backend, `CONFIG_AUTOROE_UART_BAUD` is never defined, causing the preprocessor to fail on line 21 of `sensor_input.c`.

## Fix

Added fallback entries to `firmware/esp32s3_swarmsense/sdkconfig.defaults`:

```
CONFIG_AUTOROE_INPUT_BACKEND_UART=n
CONFIG_AUTOROE_UART_BAUD=921600
```

This ensures `CONFIG_AUTOROE_UART_BAUD` is always defined in sdkconfig, regardless of backend selection. The default value (921600) matches Kconfig.projbuild line 94.

## Key Facts

- Kconfig default for `AUTOROE_UART_BAUD`: 921600 (Kconfig.projbuild line 94)
- Kconfig condition: `depends on AUTOROE_INPUT_BACKEND_UART`
- Affected file: `components/swarmsense_sensor_input/swarmsense_sensor_input.c` line 21
- Fix location: `firmware/esp32s3_swarmsense/sdkconfig.defaults`