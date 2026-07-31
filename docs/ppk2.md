# PPK2 Power Measurement Boundary

## Current state

The connected Power Profiler Kit II is registered by USB serial `D9BCD57B39C3`. It currently has
only its USB cable attached; it is not connected to an nRF52840 DUT. The repository can therefore
prove discovery and read metadata, but it cannot yet report current, energy, or digital events.

The safe host commands are:

```bash
uv run python scripts/hardware/ppk2.py discover
uv run python scripts/hardware/ppk2.py metadata --dry-run
scripts/hardware/run_privileged.sh scripts/hardware/ppk2.py metadata
```

The privileged wrapper is only a session workaround for missing `dialout` permissions. Normal
udev/group permissions are preferred on a maintained host. The metadata implementation exposes
only the observed `0x19` request. It deliberately has no command that enables DUT power, changes
voltage, selects a measurement mode, or starts acquisition.

The standalone role profiler is already buildable without the PPK2 connection. A cycling image
with UART role markers linked at 23,432 B Flash / 7,744 B static SRAM; a fixed SLEEP image with all
UART/GPIO output disabled linked at 11,642 B / 7,360 B. These are build results, not power results:

```bash
uv run west -z "$ZEPHYR_BASE" build -p always -b nrf52840dk/nrf52840 \
  firmware/nrf52840/power_profile --build-dir /tmp/autorole-power-profile -- \
  -DAUTOROLE_PROFILE_POWER=1

uv run west -z "$ZEPHYR_BASE" build -p always -b nrf52840dk/nrf52840 \
  firmware/nrf52840/power_profile --build-dir /tmp/autorole-power-sleep -- \
  -DAUTOROLE_PROFILE_POWER=1 -DAUTOROLE_POWER_FIXED_ROLE=0 \
  -DAUTOROLE_POWER_UART_MARKERS=0 \
  -DEXTRA_CONF_FILE="$PWD/firmware/nrf52840/power_profile/low_power.conf"
```

Nordic's supported user path is the
[Power Profiler app and its source](https://github.com/NordicSemiconductor/pc-nrfconnect-ppk).
It is an interactive app, not a supported stable headless API. Nordic also states that a public
PPK2 automation API is unavailable; the commonly used
[IRNAS Python package](https://github.com/IRNAS/ppk2-api-python) is third-party GPLv2 software.
AutoRole does not vendor that package into its MIT source. Any future adapter must pin its version,
record it in every trace manifest, and fail closed on incompatible firmware.

## Wiring gate

Use the official [PPK2 user guide](https://docs.nordicsemi.com/r/bundle/ug_ppk2/) and the exact DK
revision printed on the board before moving solder bridges or headers. For target-SoC-only current,
the preferred route is Source Meter mode through the nRF52840 DK current-measurement header after
the documented supply-path preparation. The alternative Ampere Meter mode requires a separate,
clean external supply. In either mode:

- PPK2 output must be off while wiring is changed.
- The target voltage profile is hard-limited to 1.7--3.6 V; 3.0 or 3.3 V is the normal candidate.
- Competing target supply paths must be disconnected. Program first, then remove the interface-MCU
  USB connection before a target-only capture.
- PPK2 and DUT ground must be common. Logic VCC must be tied to the DUT logic supply before any
  digital input is attached.
- One known load and one idle DUT trace are required before an AutoRole energy trace is accepted.

Nordic's DK guide documents the required
[board preparation](https://docs.nordicsemi.com/bundle/ug_nrf52840_dk/page/UG/dk/prepare_board.html),
[nRF-only isolation](https://docs.nordicsemi.com/r/bundle/ug_nrf52840_dk/page/ug/dk/nrf_only_mode.html),
and [measurement caveats](https://docs.nordicsemi.com/r/bundle/ug_nrf52840_dk/page/ug/dk/hw_measure_current.html).
A virtual COM connection can change the measured load, so USB-relay and target-only energy are
separate experiments.

## Digital phase markers

PPK2 samples D0--D7 in the same 32-bit word as current, so sample index—not host wall-clock time—is
the alignment key. The provisional signal contract is:

| Input | Meaning |
| --- | --- |
| D0 | trial gate |
| D1 | sensing active |
| D2 | inference active |
| D3 | transmit active |
| D4 | receive active |
| D5 | role decode / scheduling active |
| D6 | fault, reset, or overflow |
| D7 | step/frame synchronization |

These are interval lines and may overlap; they are not a one-hot role encoding. Role latents and
configuration belong in the structured run manifest. Marker pulses should be at least 100 us so a
100 ksample/s trace contains multiple samples. Before the trial gate opens, D7 emits four 1 ms
high/1 ms low pulses; incomplete preamble or missing gate close invalidates the run.

Concrete MCU pins are intentionally not fixed until the connected DK revision and devicetree are
checked against UART, LEDs, buttons, NFC, QSPI, and radio use. One PPK2 measures one board at a time.
Marker-only and marker-disabled controls quantify GPIO/input overhead.

## Trace contract

The acquisition implementation will retain lossless primary evidence:

```text
artifacts/power/<run-id>/
  samples.raw32le
  manifest.json
  samples.npz
  summary.json
```

The [official serial implementation](https://github.com/NordicSemiconductor/pc-nrfconnect-ppk/blob/main/src/device/serialDevice.ts)
shows 32-bit little-endian USB words: ADC bits 0--13, range bits 14--16, a six-bit rolling counter
in bits 18--23, and D0--D7 in bits 24--31. At 100 ksample/s, raw storage is about 400 kB/s.
Every capture must retain the raw words and calibration metadata. The structural verifier rejects a
non-multiple-of-four byte count, counter gaps, invalid range codes, or ADC saturation. With
`--require-markers`, it additionally requires one closed D0 trial gate, the four-pulse D7 preamble,
and no high marker pulse shorter than 100 us. It does not silently interpolate missing samples.

The official `.ppk2` session container is a different saved representation and is not assumed to be
stable. Before automated capture is accepted, record one short trace in the official app and export
both `.ppk2` and CSV as a local golden comparison.

Offline raw integrity can be checked before any current conversion:

```bash
uv run python scripts/hardware/ppk2.py verify artifacts/power/<run-id>/samples.raw32le
uv run python scripts/hardware/ppk2.py verify \
  artifacts/power/<run-id>/samples.raw32le --require-markers
```

At constant supply voltage and 100 ksample/s, event energy is computed as
`E_uJ = V_volts * sum(I_uA) * 1e-5`. Report both absolute event energy and matched-idle incremental
energy across independent captures; adjacent 100 kHz samples are not independent replicates.
