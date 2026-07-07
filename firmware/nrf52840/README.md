# nRF52840 firmware skeleton

This directory contains the initial Zephyr/C++ skeleton for the AutoRole-Tiny MCU runtime. It is intentionally minimal: the first hardware milestone is data replay + local int8 inference + mailbox + role schedule, not a full production BLE Mesh stack.

## Build strategy

Recommended first prototype path:

1. Use **hand-written int8 kernels** for the small AutoRole Cell.
2. Keep weights in `generated/weights_autorole.h`, exported from Python.
3. Run a timer-driven loop: sample/replay -> infer -> role schedule -> radio/mailbox -> log.
4. Keep debug telemetry and LED behavior behind compile-time flags.

Optional later path:

- Enable TFLM/LiteRT Micro if the model grows beyond hand-maintained kernels or operator portability becomes more valuable than strict memory control.

## OTA strategy

- Early development: flash with SWD/J-Link or USB bootloader; do not enable OTA.
- Mid-stage batch updates: enable `prj_ota.conf` and MCUboot/mcumgr.
- Final power experiments: disable active OTA service, telemetry, and LEDs.

## Build placeholders

```bash
west build -b nrf52840dk_nrf52840 firmware/nrf52840
west build -b nrf52840dk_nrf52840 firmware/nrf52840 -- -DAUTOROLE_NODE_ID=3 -DAUTOROLE_DEBUG_LEDS=0 -DAUTOROLE_TELEMETRY=0
west flash
```

Board names may differ for your actual nRF52840 board. Update `BOARD` and overlay files accordingly.
