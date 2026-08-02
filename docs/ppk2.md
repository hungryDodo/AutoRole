# PPK2 Power Measurement Boundary

## Current state

The connected Power Profiler Kit II is registered by USB serial `D9BCD57B39C3`. Node 0 is wired as
the first DUT. The bounded capture, software cutoff, raw integrity and marker gates are operational.
Five structurally valid marker-v2 traces now exist. Their key per-run metrics have 0.11--2.17% CV,
so no more long repeats are scheduled. They remain provisional until an official Power Profiler CSV
conversion golden passes.

The safe host commands are:

```bash
uv run python scripts/hardware/ppk2.py discover
uv run python scripts/hardware/ppk2.py metadata --dry-run
scripts/hardware/run_privileged.sh scripts/hardware/ppk2.py metadata
```

The privileged wrapper is only a session workaround for missing `dialout` permissions. It runs the
container as the invoking host UID/GID so new artifacts are not root-owned. Normal udev/group
permissions are preferred on a maintained host. Power-changing capture requires the explicit
`--confirm-source-meter-wiring` flag, bounded voltage/time/current values, and always sends output
off plus sampling stop in `finally`. The current threshold is a host-side sampled-stream guard, not
a programmable hardware fuse: USB/autoranging latency can expose a bad connection before the host
observes the limit. Conversely, five samples / 0.05 ms is too short and rejects normal inrush. Two
known-good controls exceeded 20 mA for 42 samples / 0.42 ms, so the current preflight uses a
100-sample / 1 ms persistence gate. Inspect or continuity-check a suspect path before retrying it.

The standalone role profiler is already buildable without the PPK2 connection. After adding the
dimension-locked marker interface, a cycling image with UART role markers links at 23,600 B Flash /
7,744 B static SRAM; a fixed SLEEP image with all UART/GPIO output disabled links at 11,690 B /
7,360 B. The current 256-repeat D1--D4 PPK2 operator-marker image links at 22,574 B / 7,808 B.
These are build results, not power results:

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
- Competing **target** supply paths must be disconnected. The J2 interface-MCU USB may remain
  physically connected in the P21 Source Meter workflow when SW6 is in `nRF ONLY`; it powers the
  isolated DK/interface side and keeps the development cable in place. It is not a usable debug
  path during an accepted capture.
- PPK2 and DUT ground must be common. Logic VCC must be tied to the DUT logic supply before any
  digital input is attached.
- One known load and one idle DUT trace are required before an AutoRole energy trace is accepted.
- After stopping a prior acquisition, the capture tool drains delayed USB sample words until the
  input has stayed quiet for a bounded interval before requesting calibration metadata. If the
  stream never becomes quiet, it fails before enabling VOUT rather than storing binary words as
  metadata.

After separating the breadboard rails, a power-pair-only P21 trial passed 1.5 s at 3.0 V under the
20 mA / 100-sample guard. It reproduced the known-good 0.42 ms surge and settled at a 3.88 uA median.
Logic reference and D0--D7 were restored in separate power-controlled stages. Power, logic,
D0/D7 and all-channel probes all passed; five full captures then completed.

### First-trial Source Meter wiring: no soldering

Use node 0 (`SEGGER 001050215937`, former slow LED code `12`) so the DUT is reproducible. It was
programmed and verified with the marker image on 2026-08-01; its user LEDs no longer show the slow
identity pattern while the other four release-firmware boards still do. Before moving any wire,
confirm that this board is a Nordic nRF52840 DK/PCA10056 and has switches `SW6`, `SW9`, and `SW10`.
If those labels are absent, stop and identify the board revision instead of guessing.

With PPK2 power output disabled, keep the target USB connector J3 disconnected. J2 may be connected
to the computer for the reversible development workflow below. Set:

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

Keep the PPK2 USB DATA/POWER cable connected directly to the computer for 100 ksample/s capture.
Never connect the target USB connector J3, a battery, Li-Po, P20 VIN, or another target supply while
PPK2 Source Meter output is enabled. J2 is a special case: with SW6 in `nRF ONLY`, Nordic's verified
P21 guidance keeps J2 connected to power the rest of the DK while the analog signal switches isolate
the nRF52840. The measured control is decisive: a matched SLEEP window was 1,907.67 uA with J2
disconnected and 4.63 uA with J2 connected. J2-disconnected P21 data is rejected for this fixture
because the rest of the DK/voltage follower was unpowered and polluted the target path.

### Reversible flash/measure workflow

The PPK2 digital channels are inputs and cannot program the nRF52840. SW10 selects the target
supply: with SW10=`ON`, the nRF52840 is powered from P21, not J2. Therefore the combination
PPK-output-OFF + SW10=`ON` + SW6=`DEFAULT` is forbidden. It left the target unpowered while powered
DK signals were connected and was observed as weak, rapid Power/user-LED flicker.

Use one of two explicit service paths:

1. **External-supply/no-rewire:** keep J2 connected and hold PPK2 VOUT at a monitored 3.0 V. With
   both target and DK domains stable, set SW6 to `DEFAULT`, flash and verify, release the debugger,
   return SW6 to `nRF ONLY`, then power-cycle PPK2 before the accepted capture. Programming current
   is a rejected service interval, not application energy.
2. **Powered-off/manual service:** stop sampling and disable PPK2 output, isolate the PPK power and
   digital connections, leave J3 disconnected, set SW10=`OFF`, SW9=`VDD`, SW6=`DEFAULT`, and flash
   from J2's standard supply. After verify, set SW6=`nRF ONLY`, then SW10=`ON`, restore the P21 and
   marker wiring while VOUT is off, and only then enable the monitored 3.0 V output.

Never move SW6 to `DEFAULT` while SW10=`ON` and P21 is unpowered. Never enable J3, a battery or a
second target source in parallel with PPK2 VOUT.

An active SWD session is not a valid normal-power condition: the nRF52840 enters Debug Interface
mode and its power/peripheral behavior changes. If switch-free programming becomes important, an
external debugger can remain cabled to debug-in connector P18 while PPK2 supplies the target; the
debugger must still release the target before an accepted application trace. A bootloader/radio OTA
path is another future option, but D0--D7 cannot provide it.

The concrete unattended fixture and state machine are in
[`docs/hardware_automation.md`](hardware_automation.md). The fixed node stays in `nRF ONLY`, P18 is
used for programming, and a PPK power cycle separates SWD from the accepted capture.

This P21 route measures what PPK2 supplies through the direct nRF path and is intentionally the
reversible bring-up configuration. Very low-current paper measurements must later quantify residual
board/QSPI leakage; cutting SB40/SB10--SB15 or SB58 is not part of the first trial.

Nordic's DK guide documents the required
[board preparation](https://docs.nordicsemi.com/bundle/ug_nrf52840_dk/page/UG/dk/prepare_board.html),
[nRF-only isolation](https://docs.nordicsemi.com/r/bundle/ug_nrf52840_dk/page/ug/dk/nrf_only_mode.html),
[debug-in operation](https://docs.nordicsemi.com/r/bundle/ug_nrf52840_dk/page/ug/dk/hw_debug_in_trace.html),
and [measurement caveats](https://docs.nordicsemi.com/r/bundle/ug_nrf52840_dk/page/ug/dk/hw_measure_current.html).
A live virtual terminal or active debugger changes the measured load, so USB-relay/debug energy and
released target execution are separate experiments.

## Digital phase markers

PPK2 samples D0--D7 in the same 32-bit word as current, so sample index—not host wall-clock time—is
the alignment key. The provisional signal contract is:

| Input | Meaning |
| --- | --- |
| D0 | trial gate |
| D1 | sensing active |
| D2 | inference active |
| D3 | local message serialization active; no RF claim |
| D4 | mailbox payload construction/update active |
| D5 | role decode / scheduling active |
| D6 | fault, reset, or overflow |
| D7 | four-pulse preamble before D0, then operator-batch envelope |

These are interval lines and may overlap; they are not a one-hot role encoding. Role latents and
configuration belong in the structured run manifest. Framing pulses on D5/D7 must be at least
100 us so a 100 ksample/s trace contains multiple samples. D1--D4 instead bracket the exact work
interval and may legitimately be shorter; the framing verifier does not reject a faster kernel for
that reason. Energy for sub-100-us work must be measured by marking a repeated batch and dividing
by the operation count, rather than padding the work interval with a delay. Before the trial gate
opens, D7 emits four 1 ms high/1 ms low pulses; incomplete preamble or missing gate close invalidates
the run.

The checked Zephyr board devicetree maps the marker build to Arduino `D2`--`D9`, which avoid the
default interface UART, LEDs, buttons, NFC, and QSPI pins:

| PPK2 input | DK header | nRF52840 GPIO | Marker meaning in the current profiler |
| --- | --- | --- | --- |
| D0 | Arduino D2 | P1.03 | One complete trial gate |
| D1 | Arduino D3 | P1.04 | Exact synthetic sensor/replay preparation interval |
| D2 | Arduino D4 | P1.05 | Exact INT8 inference interval |
| D3 | Arduino D5 | P1.06 | Exact local message serialization interval; no RF claim |
| D4 | Arduino D6 | P1.07 | Exact synthetic mailbox receive/update interval |
| D5 | Arduino D7 | P1.08 | 1 ms role-transition/scheduler pulse |
| D6 | Arduino D8 | P1.10 | Fault/reset/overflow; low in a valid trial |
| D7 | Arduino D9 | P1.11 | Four-pulse preamble, then D1--D4 operator-batch envelope |

The marker-enabled image is one-shot: four D7 preamble pulses, one D0 gate covering the selected
role sequence, then a closed gate and indefinite sleep. The matching build is:

```bash
uv run west -z "$ZEPHYR_BASE" build -p always -b nrf52840dk/nrf52840 \
  firmware/nrf52840/power_profile --build-dir /tmp/autorole-power-marker -- \
  -DAUTOROLE_PROFILE_POWER=1 \
  -DAUTOROLE_POWER_GPIO_MARKERS=1 \
  -DAUTOROLE_POWER_UART_MARKERS=0 \
  -DAUTOROLE_POWER_BATCH_REPEATS=256 \
  -DEXTRA_CONF_FILE="$PWD/firmware/nrf52840/power_profile/marker.conf"
```

The Windows operator build is the reproducible evidence-producing path:

```powershell
scripts\windows\build_power_profile.ps1 -BatchRepeats 256
```

It enables GPIO markers, disables UART/console/log output, selects `marker.conf`, hashes the final
`zephyr.hex`, and writes
`firmware/nrf52840/build_power_profile/power_profile_build_manifest.json`. The manifest binds the
HEX/firmware SHA-256 to `operator_batch_v1` and its exact repeat count. A capture made for
per-operation calibration must receive that manifest at capture time; analysis rechecks the build
manifest and HEX and requires an exact match with the evidence embedded in `manifest.json`:

```bash
uv run python scripts/hardware/ppk2.py capture-series \
  --port /dev/<ppk2> --serial <ppk2-serial> \
  --out artifacts/power/<series-id> \
  --firmware-sha256 <sha256-from-build-manifest> \
  --power-profile-manifest \
    firmware/nrf52840/build_power_profile/power_profile_build_manifest.json \
  --powered-seconds <bounded-seconds> --confirm-source-meter-wiring
```

`--operator-batch-repeats` remains accepted for old workflows, but it is only a consistency check
when a verified manifest is present; it cannot override the manifest. Without a verified build
manifest, `capture-series` requires `--unsafe-exploratory`, and `analyze-roles` requires that flag
before it will apply a legacy CLI repeat divisor. Such outputs carry
`calibration_evidence_eligible=false` and must not be used as calibrated operator-energy evidence.
Missing build artifacts, changed hashes, missing capture bindings, or repeat/contract mismatches
fail closed. Supplying a build manifest only after an unbound capture does not retroactively make
that capture verified.

`AUTOROLE_POWER_BATCH_REPEATS=256` is the current short-operator measurement default, not a
universal optimum. D1--D4 and D7 go high around the same repeated batch; analysis subtracts the
matched idle energy for the marked duration and divides by the declared repeat count. D3 measures
CPU-side packing only and D4 measures mailbox construction/update only, so neither value may be
reported as radio transmit or receive energy.

One PPK2 measures one board at a time. Marker-only and marker-disabled controls quantify GPIO/input
overhead. The first profiler still uses synthetic sensing and message preparation without real RF;
the markers do not turn those activities into sensor/radio energy evidence.

## Trace contract

Each accepted capture initially retains lossless primary evidence. Derived files appear only after
their corresponding analysis or retention command succeeds:

```text
artifacts/power/<run-id>/
  samples.raw32le
  manifest.json
  role_energy.json       # after role/operator analysis
  raw_retention.json     # only if verified raw is later pruned
```

Series manifests and aggregates live beside, rather than inside, their member capture directories.
Older pre-marker captures may contain `summary.json`; `samples.npz` is not part of the current
capture contract. A provisional series may eventually replace extra `samples.raw32le` files with
hash-bearing `raw_retention.json` tombstones under the policy below.

The [official serial implementation](https://github.com/NordicSemiconductor/pc-nrfconnect-ppk/blob/main/src/device/serialDevice.ts)
shows 32-bit little-endian USB words: ADC bits 0--13, range bits 14--16, a six-bit rolling counter
in bits 18--23, and D0--D7 in bits 24--31. At 100 ksample/s, raw storage is about 400 kB/s.
Every capture must retain raw words through integrity, marker, calibration and derived-analysis
gates. The structural verifier rejects a
non-multiple-of-four byte count, counter gaps, invalid range codes, or ADC saturation. With
`--require-markers`, it additionally requires one closed D0 trial gate, the four-pulse D7 preamble
and bounded D5 role-framing pulses. Exact-work D1--D4 pulses may be shorter than 100 us. It does not
silently interpolate missing samples.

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

## Repeat and retention policy

Long captures start with three independent power cycles. Extend to five only when a key metric has
CV above 5%, a candidate difference is comparable to measurement variation, an integrity anomaly
needs isolation, or an agreed paper protocol requires it. The completed five-cycle marker-v2 series
already has low variation, so it is closed.

After a provisional series has hash-matched per-run analyses and an aggregate, retain three raw
replicates plus all small manifests, analyses and SHA-256 values. Extra raw files can be removed only
with the fail-closed command below; it is read-only unless the explicit deletion flag is present and
leaves `raw_retention.json` as a tombstone:

```bash
uv run python scripts/hardware/ppk2.py prune-raw artifacts/power/<run-id>
uv run python scripts/hardware/ppk2.py prune-raw \
  artifacts/power/<run-id> --delete-verified-raw
```

Paper-eligible raw captures are not pruned; keep them locally or move them to a named, checksum-
verified external archive. Aborted and superseded local traces can be deleted after their diagnostic
finding is recorded in `docs/planning/findings.md`.
