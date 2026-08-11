# Unattended Five-Node Hardware Loop

## Scope

The first unattended target is deliberately narrow and testable:

- build and program all five nRF52840 nodes without moving cables or switches;
- measure one fixed representative node (currently node 3) with the single PPK2;
- retain lossless current words, GPIO markers, firmware/model hashes and programmer logs;
- force the PPK2 output off after success, timeout, programmer failure or overcurrent;
- keep programming/debug activity outside every accepted application-power interval.

One PPK2 has one analog measurement path. It cannot measure five independently powered boards at
the same time. A single fixed DUT is sufficient for matched operator/firmware A/B energy profiling;
rotating the PPK2 across all five nodes is a separate fixture expansion for board-to-board variance.

## Current hardware state

Node 3 (probe `001050299869`) is now the fixed measurement DUT at `SW6=DEFAULT`, `SW9=VDD`,
`SW10=OFF`, `SW8=ON`; SB40 is operator-declared open. Without a multimeter this is a functional
isolation hypothesis, not a measured open-circuit resistance. J2 remains
connected to power the interface MCU/onboard J-Link. PPK2 VOUT supplies the target-side P22
`VDD_nRF` pin and PPK2/DK grounds are common. The user has reconfirmed the D0--D7, logic-ground and
3.0 V logic-reference wiring is correct. A later exact-probe service reflash produced a complete
150 s five-role capture with valid D7 preamble, closed D0 gate and D1--D5 activity, so the marker
path is now verified. J3 is disconnected, VIN is unused, and PPK2 output and sampling are normally
kept off between bounded sessions.

This fixed wiring passed a bounded 3.0 V Source Meter preflight. With PPK2 powering the target, the
exact node-3 onboard probe identified the nRF52840, performed one targeted recover/program/verify,
and the scalar v3 image cold-booted with UART telemetry. A later PPK off/on transition left the
onboard J-Link unable to read the SWD DPIDR. Two later cold-power relays also received no node-0
UART on the earlier node-0 fixture, despite a stable powered-current regime. USB reset, physical
J2 power cycles,
connect-under-reset, serial-control toggles and 3.3 V did not make the path repeatable. Therefore
SoC-only current acquisition is available, but semantic boot validation and repeatable
flash-after-target-power-cycle are explicit blockers.

The earlier P21/SW6=`nRF ONLY` five-role series remains dated measurement evidence, not current
wiring guidance. Its five captures had 15,350,048 counter-continuous samples each and valid marker
framing. Absolute current remains provisional until an official Power Profiler conversion golden
passes.

## Fixed-DUT MVP

The current switch-free fixture uses two independent USB control paths:

```text
host
  +-- PPK2 USB -------- P22 VDD_nRF/GND + D0..D7 ----- node 3 target
  +-- J2 USB ---------- onboard J-Link SWD/UART ------- node 3 target
  |                      (SB40 open; interface domain separately powered)
  +-- four onboard J-Links --------------------------- nodes 1..4
```

No switch movement is required. PPK2 controls target power/current; J2 keeps the programmer domain
alive. One host state machine must control those independent processes and close the debugger
before accepted energy. An independently powered external probe on P18 remains a fallback if the
onboard SWD reconnect defect cannot be isolated. OTA is a fleet-update path, but its slot,
transport and update-energy costs keep it separate from maximum-Flash experiments.

### Declarative service-power gate

`configs/hardware/unattended_lab.yaml` schema v2 declares the fixed P22 snapshots under
`service_power_plan.steps`. Every step supplies a unique label, an `expected_mode`, and all of the
SW6, SW10, SB40, PPK output/voltage/route, PPK digital path, J2, J3 and other-supply fields. The
plan and every adjacent transition are validated before `unattended_lab.py preflight` starts board
or PPK2 discovery. An incomplete, unknown, parallel-supply or unapproved cross-route plan fails
closed. The current read-only preflight sees all five probes and PPK2. The successful node-3
cold-power service reflash plus the bounded exact-session executor close the former SWD/executor
blockers; this is fixed-DUT automation readiness, not paper-energy acceptance.
`unattended_lab.py plan --dry-run` prints the normalized sequence without accessing devices.

This gate validates operator declarations only. Its output deliberately reports
`declaration_only=true` and `physical_state_observed=false`: the host cannot sense SW6/SW10/SB40,
cable placement or the actual target supply route with the present fixture. The existing
`switch_contract` is also an acknowledgment, not sensor readback. A human inspection or future
fixture interlock/readback must establish that the physical wiring matches the declaration before
any real flashing or measurement is authorized.

### Automation state machine

Every transition is bounded and logged. Any failure jumps directly to `OFF_SAFE`.

1. `OFF_SAFE`: issue PPK output-off and sampling-stop commands; close stale programmer/serial
   processes.
2. `INVENTORY`: require the configured five node identities, PPK2 serial, declared exact programmer
   and writable artifact location. Do not infer identity from USB port order.
3. `BUILD`: build each node, hash the ELF/HEX/model header and record Flash/static SRAM/stack
   configuration. Reject a missing or stale artifact.
4. `FLASH_OTHERS`: program and verify nodes 1--4 by explicit probe serial. Parallelism is allowed
   only after a serial-isolation test.
5. `POWER_DUT_FOR_SWD`: start PPK sampling, configure 3.0 V, enable node 3 and enforce the bounded
   software overcurrent cutoff while programming is in progress.
6. `FLASH_DUT`: program and verify node 3 through the declared exact probe. On timeout or failure,
   terminate the programmer and disable PPK output.
7. `RELEASE_SWD`: close the debugger and prove no debug process remains active.
8. `POWER_CYCLE`: only after the reconnect gate passes, disable PPK output, wait a bounded discharge
   interval, then start a fresh capture. This clears Debug Interface state; an attached or active
   SWD session is never part of accepted application energy.
9. `CAPTURE`: require the four-pulse D7 preamble, one closed D0 trial gate and the declared D5 role/
   schedule sequence. D1--D4 mark actual short work intervals rather than role-wide permissions.
   A short-probe D0-high-only or all-low result remains an agent diagnostic and must not create a
   human rewiring action; only a valid framed probe may advance to long capture.
10. `VERIFY`: reject raw counter gaps, partial words, illegal ranges, ADC saturation, open gates,
   unexpected marker edges, overcurrent or firmware/probe identity mismatch.
11. `ANALYZE`: compute absolute and matched-idle energy, store hashes/provenance, then return to
    `OFF_SAFE` before producing a success result.

The host runner must own new artifacts as the invoking human user even when a privileged device
container supplies temporary serial permissions. Root-owned experiment directories are not an
acceptable steady-state workflow.

### Latency gate semantics

The 20 ms runtime gate applies to each profiled `AR1 STEP` inference invocation, separately for
the required empty and four-neighbor mailbox phases. The linear p95 must be **strictly** below
20 ms; `inference_stride` changes the cadence between calls and does not multiply or otherwise
relax that per-call deadline.

### Acceptance matrix

The fixed-DUT reflash-and-measure loop is considered unattended only after all of these pass:

- five consecutive build/program/verify/boot cycles with no human action;
- forced programmer failure, PPK timeout and synthetic overcurrent each leave the PPK output off;
- debugger-attached versus released controls quantify service-state overhead;
- three independent power cycles per retained operator point, using a seeded interleaved ordering;
  extend to five only for CV above 5%, a close candidate decision or an explicit paper protocol;
- scalar, direct DSP and CMSIS-NN tile candidates are measured with identical image inputs,
  schedule and board;
- every accepted trace passes the official-CSV current conversion golden;
- the firmware hash used for energy is linked to its Flash, static SRAM, scratch, stack and latency
  report.

## Five-way measurement expansion

Measuring every board with one PPK2 requires additional switching hardware; software alone cannot
create five analog current channels. The fixture needs:

- one independently switchable auxiliary supply for non-selected boards;
- a 5:1, break-before-make PPK2 power mux so VOUT is never shorted to another supply;
- a 5:1 SWD mux for VTref, SWDIO, SWDCLK and RESET, or one dedicated programmer per target;
- an 8-by-5 digital-marker mux to prevent multiple GPIO outputs from driving one PPK2 input;
- hardware current limiting/eFuse and a controller whose reset/default state disconnects PPK VOUT;
- explicit readback of selected power/SWD/marker channel before output enable.

This expansion measures boards sequentially. It does not change the model execution semantics and
should be built only if fixed-node repeats show material between-board variance or a reviewer-facing
claim requires it.

## Batch update path for future Dongles

For 20--30 nRF52840 Dongles, wired USB DFU is the first batch candidate. The board's documented
options are the factory Nordic bootloader, MCUboot serial recovery and an external probe:
[nRF52840 Dongle programming](https://docs.zephyrproject.org/latest/boards/nordic/nrf52840dongle/doc/index.html).
Each device still needs one-time identity/key/bootloader provisioning. The host should update in
small bounded batches, verify the signed image, boot it as a test image, run a self-test and confirm
it only after success. MCUboot test swaps provide rollback when the image is not confirmed:
[MCUboot design](https://docs.mcuboot.com/design.html).

BLE SMP is a per-node GATT transfer and does not turn one upload into a broadcast. Bluetooth Mesh
BLOB/DFU is a true one-to-many future option, but Zephyr currently labels the implementation
experimental and documents roughly 1 kbps under ideal conditions (about 10--15 minutes for 100 kB):
[Bluetooth Mesh BLOB transfer](https://docs.zephyrproject.org/latest/services/connectivity/bluetooth/api/mesh/blob.html).
It stays behind wired USB DFU until signed transfer, interruption, recovery and fleet-state tests
pass.

The current host layer validates, plans and fault-simulates this rollout. It requires a rehashed
rollback artifact for every current image, uses a one-node canary and at most five nodes per later
batch, and exercises pre-confirmation rollback plus partial-confirmation quarantine. It still
reports `ready_to_execute=false` because no real transport/device-attestation adapter implements
upload, target self-test or confirmation. See
[`docs/ota.md`](ota.md#host-only-fleet-preparation) for the read-only commands.

## Immediate physical requirements

No additional PPK2, marker or switch operation is required now. The next physical diagnostic is a
separately powered nRF52-capable external probe on P18, or a fixture with verified interface-domain
power control. Repeating J2 unplug/replug is no longer useful evidence. Do not buy or wire a
five-way mux until the fixed-DUT acceptance matrix establishes that it is needed.
