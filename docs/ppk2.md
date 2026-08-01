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

The standalone role profiler is already buildable without the PPK2 connection. After adding the
dimension-locked marker interface, a cycling image with UART role markers links at 23,600 B Flash /
7,744 B static SRAM; a fixed SLEEP image with all UART/GPIO output disabled links at 11,690 B /
7,360 B. The PPK2 GPIO-marker image links at 22,590 B / 7,808 B. These are build results, not power
results:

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
the first physical trial uses the reversible P21 direct-supply route below. It requires no cut or
solder operation. A later precision trial can use Source Meter mode through P22 after cutting SB40,
but only after the no-cut trial is validated. Ampere Meter mode requires a separate, clean external
supply and is not the first-trial configuration. In every mode:

- PPK2 output must be off while wiring is changed.
- The target voltage profile is hard-limited to 1.7--3.6 V; 3.0 or 3.3 V is the normal candidate.
- Competing target supply paths must be disconnected. Program first, then remove the interface-MCU
  USB connection before a target-only capture.
- PPK2 and DUT ground must be common. Logic VCC must be tied to the DUT logic supply before any
  digital input is attached.
- One known load and one idle DUT trace are required before an AutoRole energy trace is accepted.

### First-trial Source Meter wiring: no soldering

Use node 0 (`SEGGER 001050215937`, former slow LED code `12`) so the DUT is reproducible. It was
programmed and verified with the marker image on 2026-08-01; its user LEDs no longer show the slow
identity pattern while the other four release-firmware boards still do. Before moving any wire,
confirm that this board is a Nordic nRF52840 DK/PCA10056 and has switches `SW6`, `SW9`, and `SW10`.
If those labels are absent, stop and identify the board revision instead of guessing.

With PPK2 power output disabled and both DK USB connectors unplugged, set:

- `SW6` to **nRF ONLY**.
- `SW9` to **VDD**.
- `SW10` (`VEXT -> nRF`) to **ON**.
- The DK power switch to **ON**.

Then make these power/reference connections by the printed signal names, not by an assumed
left/right orientation:

| From | To nRF52840 DK | Purpose |
| --- | --- | --- |
| PPK2 measurement `VOUT` | P21 positive/external-supply pin | 3.0 V Source Meter supply |
| PPK2 measurement `GND` | P21 `GND` | Current-path ground |
| PPK2 logic `VCC` | the same P21 positive/VOUT net | Digital-input threshold reference |
| PPK2 logic `GND` | the same P21 `GND` net | Digital-input ground reference |

Leave PPK2 `VIN` disconnected: it is only used in Ampere Meter mode. There is no separate voltage
sense wire on PPK2. In Source Meter mode, PPK2 supplies the configured voltage and measures current;
the first run uses 3.0 V. Measuring time-varying DUT voltage requires a separate oscilloscope or
voltage instrument.

Keep the PPK2 USB DATA/POWER cable connected to the computer, preferably directly rather than
through a hub for 100 ksample/s capture. The DK interface-MCU USB is used only to flash the image and
must be removed before the power capture. Do not connect either DK USB port, a battery, Li-Po, P20
VIN, or another bench supply while PPK2 Source Meter output is enabled.

This P21 route measures what PPK2 supplies through the direct nRF path and is intentionally the
reversible bring-up configuration. Very low-current paper measurements must later quantify residual
board/QSPI leakage; cutting SB40/SB10--SB15 or SB58 is not part of the first trial.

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

The checked Zephyr board devicetree maps the marker build to Arduino `D2`--`D9`, which avoid the
default interface UART, LEDs, buttons, NFC, and QSPI pins:

| PPK2 input | DK header | nRF52840 GPIO | Marker meaning in the current profiler |
| --- | --- | --- | --- |
| D0 | Arduino D2 | P1.03 | One complete trial gate |
| D1 | Arduino D3 | P1.04 | Synthetic sensing/replay role interval |
| D2 | Arduino D4 | P1.05 | Exact INT8 inference interval |
| D3 | Arduino D5 | P1.06 | Message/TX-preparation role interval; no RF claim |
| D4 | Arduino D6 | P1.07 | Mailbox receive/aggregation role interval |
| D5 | Arduino D7 | P1.08 | 1 ms role-transition/scheduler pulse |
| D6 | Arduino D8 | P1.10 | Fault/reset/overflow; low in a valid trial |
| D7 | Arduino D9 | P1.11 | Four-pulse preamble, then inference frame timing |

The marker-enabled image is one-shot: four D7 preamble pulses, one D0 gate covering the selected
role sequence, then a closed gate and indefinite sleep. The matching build is:

```bash
uv run west -z "$ZEPHYR_BASE" build -p always -b nrf52840dk/nrf52840 \
  firmware/nrf52840/power_profile --build-dir /tmp/autorole-power-marker -- \
  -DAUTOROLE_PROFILE_POWER=1 \
  -DAUTOROLE_POWER_GPIO_MARKERS=1 \
  -DAUTOROLE_POWER_UART_MARKERS=0 \
  -DEXTRA_CONF_FILE="$PWD/firmware/nrf52840/power_profile/marker.conf"
```

One PPK2 measures one board at a time. Marker-only and marker-disabled controls quantify GPIO/input
overhead. The first profiler still uses synthetic sensing and message preparation without real RF;
the markers do not turn those activities into sensor/radio energy evidence.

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
