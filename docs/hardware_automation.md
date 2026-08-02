# Unattended Five-Node Hardware Loop

## Scope

The first unattended target is deliberately narrow and testable:

- build and program all five nRF52840 nodes without moving cables or switches;
- measure one fixed representative node (node 0) with the single PPK2;
- retain lossless current words, GPIO markers, firmware/model hashes and programmer logs;
- force the PPK2 output off after success, timeout, programmer failure or overcurrent;
- keep programming/debug activity outside every accepted application-power interval.

One PPK2 has one analog measurement path. It cannot measure five independently powered boards at
the same time. A single fixed DUT is sufficient for matched operator/firmware A/B energy profiling;
rotating the PPK2 across all five nodes is a separate fixture expansion for board-to-board variance.

## Current hardware state

Node 0 is fixed at `SW6=nRF ONLY`, `SW9=VDD`, `SW10=ON` and is supplied at 3.0 V through P21.
PPK2 D0--D7 are connected to Arduino D2--D9. J3 remains disconnected. J2 supplies the rest of the
DK/voltage follower. Node 0's onboard SEGGER interface may enumerate over J2, but `nRF ONLY`
electrically isolates its SWD/UART path from the target, so it cannot provide unattended target
programming in this state.

The J2 control is decisive. In the same one-second SLEEP window, the P21 current changed from
1,907.67 uA with J2 disconnected to 4.63 uA with J2 connected. The disconnected condition is
therefore rejected as leakage/back-power contamination for this fixture. Nordic's direct-supply
guide likewise requires the rest of the DK to be powered so SoC pins are not attached to unpowered
devices and explains that the voltage follower needs a 5 V DK supply:
[nRF52840 SoC direct supply](https://docs.nordicsemi.com/r/bundle/ug_nrf52840_dk/page/ug/dk/direct_supply.html).

Five J2-connected five-role captures completed with 15,350,048 counter-continuous samples each,
valid D0/D5/D7 framing, no invalid range and no ADC saturation. Same-firmware measurement is now
repeatable without moving a switch. End-to-end reflash-then-measure is still blocked because the
external P18 programmer serial is not configured **and** the host executor/failure drills have not
been implemented. `fixture_preflight_ready` covers only identities plus the declared wiring
contract; it never means that the unattended executor exists. The energy result remains provisional
until an official Power Profiler CSV conversion golden passes.

## Fixed-DUT MVP

The preferred switch-free fixture uses two independent USB control paths:

```text
host
  +-- PPK2 USB -------- P21 VOUT/GND + D0..D7 -------- node 0
  +-- external SWD ---- P18 VTref/SWDIO/SWDCLK/GND --- node 0
  +-- J2 5 V ----------------------------------------- node 0 DK support domains
  +-- four onboard J-Links --------------------------- nodes 1..4
```

Node 0 remains in `nRF ONLY`; no software needs to actuate SW6. A dedicated external probe programs
the target through P18 while PPK2 supplies VDD_nRF. Nordic explicitly supports P18 for an external
debugger in nRF-only mode:
[debug input and trace](https://docs.nordicsemi.com/r/bundle/ug_nrf52840_dk/page/ug/dk/hw_debug_in_trace.html).
PPK2 does not control the debugger. One host state machine controls the PPK2 serial protocol and the
programmer process separately.

The no-extra-probe fallback uses J2 and manual SW6/SW10 changes. It must either keep a monitored
PPK 3.0 V target supply active while SW6 is `DEFAULT`, or fully isolate the PPK path and set
SW10=`OFF` before standard J2-powered flashing. PPK-OFF + SW10=`ON` + SW6=`DEFAULT` is an invalid
brownout/back-power condition. The manual fallback is useful for bring-up but is not unattended.
OTA is another fallback, but its slot, transport and update-energy cost make it unsuitable as the
only path for maximum-Flash experiments.

### Declarative service-power gate

`configs/hardware/unattended_lab.yaml` declares each manual fallback snapshot under
`service_power_plan.steps`. Every step supplies a unique label, an `expected_mode`, and all of the
SW6, SW10, PPK output/voltage/path, PPK digital path, J2, J3 and other-supply fields. The plan and
every adjacent transition are validated before `unattended_lab.py preflight` starts board or PPK2
discovery. An incomplete, unknown, parallel-supply or unapproved cross-route plan fails closed.
`unattended_lab.py plan --dry-run` prints the normalized sequence without accessing devices.

This gate validates operator declarations only. Its output deliberately reports
`declaration_only=true` and `physical_state_observed=false`: the host cannot sense SW6/SW10,
cable placement or the actual target supply route with the present fixture. The existing
`switch_contract` is also an acknowledgment, not sensor readback. A human inspection or future
fixture interlock/readback must establish that the physical wiring matches the declaration before
any real flashing or measurement is authorized.

### Automation state machine

Every transition is bounded and logged. Any failure jumps directly to `OFF_SAFE`.

1. `OFF_SAFE`: issue PPK output-off and sampling-stop commands; close stale programmer/serial
   processes.
2. `INVENTORY`: require the configured five node identities, the PPK2 serial, the external probe
   identity and writable artifact location. Do not infer identity from USB port order.
3. `BUILD`: build each node, hash the ELF/HEX/model header and record Flash/static SRAM/stack
   configuration. Reject a missing or stale artifact.
4. `FLASH_OTHERS`: program and verify nodes 1--4 by explicit probe serial. Parallelism is allowed
   only after a serial-isolation test.
5. `POWER_DUT_FOR_SWD`: start PPK sampling, configure 3.0 V, enable node 0 and enforce the bounded
   software overcurrent cutoff while programming is in progress.
6. `FLASH_DUT`: program and verify node 0 through P18. On timeout or failure, terminate the
   programmer and disable PPK output.
7. `POWER_CYCLE`: close the debugger, disable PPK output, wait a bounded discharge interval, then
   start a fresh capture. This clears Debug Interface state; an attached or active SWD session is
   never part of accepted application energy.
8. `CAPTURE`: require the four-pulse D7 preamble, one closed D0 trial gate and the declared D5 role/
   schedule sequence. D1--D4 mark actual short work intervals rather than role-wide permissions.
9. `VERIFY`: reject raw counter gaps, partial words, illegal ranges, ADC saturation, open gates,
   unexpected marker edges, overcurrent or firmware/probe identity mismatch.
10. `ANALYZE`: compute absolute and matched-idle energy, store hashes/provenance, then return to
    `OFF_SAFE` before producing a success result.

The host runner must own new artifacts as the invoking human user even when a privileged device
container supplies temporary serial permissions. Root-owned experiment directories are not an
acceptable steady-state workflow.

### Acceptance matrix

The fixed-DUT reflash-and-measure loop is considered unattended only after all of these pass:

- five consecutive build/program/verify/boot cycles with no human action;
- forced programmer failure, PPK timeout and synthetic overcurrent each leave the PPK output off;
- J2/external-probe connected versus isolated controls quantify residual leakage;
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

The current host layer only validates and plans this rollout. It uses a one-node canary and at most
five nodes per later batch, but always reports `ready_to_execute=false` because transport,
test-boot, confirmation and rollback executors are not implemented. See
[`docs/ota.md`](ota.md#host-only-fleet-preparation) for the read-only commands.

## Immediate physical requirements

No additional PPK2 or marker rewiring is required now. To close the switch-free MVP, the remaining
hardware requirement is a dedicated nRF52-capable SWD probe plus a correctly keyed 10-pin cable to
node 0 P18. A default-open signal relay is added only if the attached-probe A/B shows measurable
leakage after the debugger process closes. Do not buy or wire the five-way mux until the fixed-DUT
acceptance matrix establishes that it is needed.
