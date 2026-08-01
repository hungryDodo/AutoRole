# nRF52840 AutoRole Power Profiling

## Scope

The power profiler is an independent Zephyr application under
`firmware/nrf52840/power_profile/`. It does not compile or replace the normal
`firmware/nrf52840/src/main.cpp`, so the AutoRole runtime, two-node profiling, compute
profiling and radio profiling entry points remain unchanged.

## Role cycle

One flash image loops through these roles in order:

1. `SLEEP`: no inference; the application sleeps for the complete role window.
2. `SENTINEL`: low-frequency synthetic sensor replay and low-frequency INT8 inference.
3. `SCOUT`: high-frequency synthetic sensor replay and high-frequency INT8 inference.
4. `RELAY`: INT8 inference plus local mailbox/message preparation.
5. `REPORTER`: INT8 inference plus local outgoing result packing.

Each role lasts 30 seconds by default. UART emits only the start marker and role transition
markers:

```text
POWER_PROFILE_START
POWER_ROLE=SLEEP
POWER_ROLE=SENTINEL
POWER_ROLE=SCOUT
POWER_ROLE=RELAY
POWER_ROLE=REPORTER
```

`RELAY` and `REPORTER` deliberately perform no BLE transmission or reception. They measure
only inference and message-preparation compute because radio power is already covered by the
separate radio profiling firmware.

## Build

```powershell
.\scripts\windows\build_power_profile.ps1
```

Equivalent command:

```powershell
west build -p always `
  -b nrf52840dk/nrf52840 `
  firmware\nrf52840\power_profile `
  -d firmware\nrf52840\build_power_profile `
  -- `
  -DAUTOROLE_PROFILE_POWER=1 `
  -DAUTOROLE_POWER_ROLE_SECONDS=30
```

Expected image:

```text
firmware/nrf52840/build_power_profile/zephyr/zephyr.hex
```

## Measurement boundary

- Keep the UART connection only long enough to establish the marker timing. A connected
  virtual COM port can affect current readings.
- For final PPK2 runs, use the predictable 30-second role order to annotate the waveform
  even after disconnecting the DK interface USB.
- Ignore boot and transition spikes when calculating each role's steady-state average.
- Report `RELAY` and `REPORTER` as simulated message-preparation states, not BLE power.
- The first PPK2 trial uses the no-solder P21 Source Meter wiring and Arduino D2--D9 marker mapping
  in `docs/ppk2.md`. The marker build is one-shot and disables UART; flash it before disconnecting
  the interface-MCU USB and enabling nRF-only direct supply.
