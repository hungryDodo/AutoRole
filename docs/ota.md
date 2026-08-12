# Firmware Update Boundary

## Decision

PPK2 D0--D7 are sampled digital inputs and cannot program the nRF52840. The default development
path is now the SB40-open P22 fixture: SW6=`DEFAULT`, SW9=`VDD`, SW10=`OFF`, J2 continuously powers
the interface MCU/J-Link, and PPK2 VOUT powers the target-side `VDD_nRF`. One recover/program/
verify/boot completed in that fixed wiring. Repeated SWD reconnect after a later PPK target-power
cycle is still unresolved, so wired service remains the default direction but is not yet called a
fully unattended loop. This path consumes no application Flash or SRAM.

OTA remains a fallback, not the current default. An active debugger changes nRF52840 power, but a
wireless updater also has non-zero resource and energy cost:

- MCUboot occupies a boot partition and a robust rollback design normally reserves primary and
  secondary image slots. The Zephyr 3.7 nRF52840 DK board layout is 48 KiB MCUboot, two 472 KiB
  image slots and 32 KiB storage. That caps one internal application image at 472 KiB instead of
  nearly 1 MiB.
- MCUboot executes before the application, so its working RAM is not simultaneously added to the
  actor's steady-state RAM. The application-side BLE/mcumgr transport, buffers and workqueue are
  resident and do increase linked Flash/static SRAM.
- An update consumes radio, Flash erase/write/verify and reset energy. Advertising or listening for
  updates can also increase idle energy. A boot-only serial recovery path avoids steady-state radio
  cost but is wired rather than OTA and gives different rollback/capacity trade-offs.
- An external QSPI secondary slot can recover internal primary-slot capacity on this DK, but adds a
  board-specific flash driver, external-memory energy/leakage and portability assumptions. It must
  be measured rather than assumed free.

The current implementation priority is preparation, not enabling OTA on the five measurement
boards: versioned fleet/image manifests, stable node identity, signed-image provenance, bounded
rollout batches, test boot/self-test/confirm and rollback states. Future Dongles use wired USB DFU
first when their USB data path is available; BLE SMP remains per-node, and Mesh BLOB/DFU is a later
one-to-many transport. The host preparation is still read-only, while the BLE SMP startup prototype
consumes target resources only when its explicit OTA build profile is selected; neither has yet
passed an update transfer or recovery test.

## Host-only fleet preparation

The versioned `autorole.fleet.v1` and `autorole.fleet-update.v2` manifests bind every target to a
node ID, hardware UID, expected current image SHA-256, target artifact SHA-256 and declared
transport capability. V2 additionally requires a hash-matching rollback artifact for the currently
confirmed image of every target; a plan cannot be formed when that artifact is missing or points at
another node's image. The read-only planner rejects duplicate YAML keys, duplicate identities,
artifact changes, stale current hashes, unsupported transports and batches larger than five. Both
validation and plan output emit `ready_to_execute=false`; there is deliberately no real transfer
subcommand yet.

```bash
uv run --frozen python scripts/hardware/plan_fleet_update.py validate \
  --fleet FLEET.yaml --update UPDATE.yaml
uv run --frozen python scripts/hardware/plan_fleet_update.py plan \
  --fleet FLEET.yaml --update UPDATE.yaml --dry-run
uv run --frozen python scripts/hardware/plan_fleet_update.py simulate \
  --fleet FLEET.yaml --update UPDATE.yaml --dry-run
```

For 30 targets, the deterministic safety schedule is one canary followed by batches of at most
five. A future executor must re-read device UID/current hash and transport availability, perform an
unconfirmed test boot, run the target self-test, verify the still-unconfirmed target hash, wait for
every member of the batch to reach that barrier, and only then request confirmation. Confirmation
is not atomic: if it partially fails, already-confirmed nodes require explicit recovery while
unconfirmed nodes roll back. The manifest now binds and rehashes the restorable previous-image
artifact, while a deterministic host executor simulation exercises transfer interruption,
self-test failure, whole-batch rollback and partial-confirmation quarantine. Manifest declarations
and simulated transitions still are not device attestation; a real transport adapter remains
disabled until it can re-read those properties from the target.

The simulator accepts one explicit failure point without touching USB, BLE or a board:

```bash
uv run --frozen python scripts/hardware/plan_fleet_update.py simulate \
  --fleet FLEET.yaml --update UPDATE.yaml --dry-run \
  --fail-node 2 --fail-action run_target_self_test
```

Its journal is sequence-numbered and binds the fleet, update and rollout-plan hashes. A successful
30-node simulation uses one canary followed by batches of at most five. A pre-confirmation failure
rolls back every staged member of the active batch and blocks later batches; failure after a
confirmation request quarantines potentially confirmed nodes instead of falsely claiming an
automatic rollback. This closes orchestration semantics in simulation only.

The transport-independent execution controller in
`src/autorole/hardware/fleet_executor.py` closes the next software boundary without enabling a
real adapter. It requires a fresh runtime attestation for every planned node before any mutation,
then re-attests each active batch immediately before its first update action. UID, probe serial,
current-image SHA, selected transport, test-boot capability, rollback path and rollback artifact
SHA must all match. A transfer failure defaults to rollback because a partial Flash write cannot be
excluded; only an explicit `mutation_started=false` observation may remain merely blocked. Partial
confirmation is quarantined rather than reported as rolled back.

A hardware-mutating adapter additionally needs an authorization object bound to the exact fleet,
update, rollout-plan and transport hashes. Fake/replay transports cover the controller in tests,
including 5- and 30-node schedules and failure injection. There is still no OpenOCD, USB DFU, BLE
or Mesh adapter wired to this API and no execution CLI, so this is not evidence of a real update,
authentication, image upload or hardware recovery. The existing planner continues to report
`ready_to_execute=false`.

## Current evidence

The historical `prj_ota.conf` was not functional: MCUmgr was disabled because ZCBOR was absent,
and the application never started Bluetooth or advertised the SMP UUID. The replacement is an
explicitly opt-in, **non-production** startup prototype. With both `prj_ota.conf` and
`-DAUTOROLE_OTA_SMP=1`, AutoRole calls `bt_enable()`, advertises the standard MCUmgr BLE service
UUID, and keeps the Zephyr image-management handler linked. The unauthenticated OS command group
is disabled; only the image group is exposed. This proves a build/startup boundary, not an update.

The prototype is absent by default. A clean release build contains neither Bluetooth nor the OTA
source/symbols, and the independent power-profile application also keeps `CONFIG_BT=n`. Sysbuild
needed an explicit `zephyr_get()` lookup for application CMake options: without it, top-level
`-DAUTOROLE_*` values stayed in the sysbuild cache while the child image silently used defaults.
The build test checks the child Ninja compile definitions and linked artifacts instead of trusting
the stale-looking child cache entries.

Matched clean Zephyr 3.7 builds with telemetry, USB relay and debug LEDs disabled measured:

| Image | Linked Flash | Linked static SRAM |
| --- | ---: | ---: |
| AutoRole application without OTA | 29,816 B | 13,516 B |
| AutoRole BLE SMP prototype application | 166,208 B | 36,336 B |
| Added application cost | 136,392 B | 22,820 B |
| MCUboot (separate boot image) | 32,642 B | 22,592 B |

The board partition is a 48 KiB bootloader, two 472 KiB slots and 32 KiB storage. Zephyr reserves
8 KiB of the primary slot for MCUboot metadata/trailer, so the application linker's reported region
is 464 KiB. MCUboot's SRAM is reused after it transfers control and is not added to application
steady-state SRAM. The sysbuild generated `zephyr.signed.bin`, but used MCUboot's bundled RSA
**test key** only to close the build pipeline; it must not be flashed or treated as release signing.

The exact sysbuild reproduction command is:

```bash
uv sync --frozen --group ota
uv run --frozen --group ota west -z "$ZEPHYR_BASE" build -p always --sysbuild \
  -b nrf52840dk/nrf52840 firmware/nrf52840 \
  --build-dir /tmp/autorole-ota-sysbuild-probe -- \
  -DSB_CONFIG_BOOTLOADER_MCUBOOT=y \
  -DEXTRA_CONF_FILE="$PWD/firmware/nrf52840/prj_ota.conf" \
  -DAUTOROLE_OTA_SMP=1 \
  -DAUTOROLE_DEBUG_LEDS=0 -DAUTOROLE_TELEMETRY=0 -DAUTOROLE_USB_RELAY=0
```

The opt-in clean build regression runs both a default application build and the sysbuild, then
checks source isolation, the effective compile definitions, MCUboot and the signed artifact:

```bash
AUTOROLE_RUN_ZEPHYR_BUILD_TESTS=1 \
  uv run --frozen --group ota pytest -q tests/test_ota_zephyr_build.py
```

No BLE scan, connection, upload or target boot was performed in this host-only step. Authentication
and device authorization, production signing/key rotation, version policy, image self-test and
confirmation on hardware, interrupted-transfer recovery on hardware, real fleet transport
execution, and OTA idle/update energy all remain open gates. Host-side rollback/barrier/failure
state transitions now have deterministic coverage. Advertising is active whenever this prototype
is disconnected, so its idle power cannot be inferred from the model-only image.

### Read-only BLE SMP attestation prerequisite

The first concrete transport slice is intentionally narrower than the injected fleet transport:
it can only attest, and exposes no upload, reset, test-boot or confirmation command. Its manifest
binds one node to an uppercase controller address, stable peer identity address, expected hardware
UID, expected active MCUboot digest, minimum boot epoch, and a credential *reference*. The only
accepted form is an approved scheme plus opaque key ID, such as
`bluez-agent:autorole-node-4`; paths, authorities, query strings, fragments and IDs containing
secret/token/material/password/passkey/private terminology are rejected. Inline credentials or key
material are not manifest fields.

The default CLI is a dry plan and performs no Bluetooth I/O:

```bash
uv run --frozen python scripts/hardware/attest_ble_smp.py \
  --manifest BLE_ATTESTATION.json
```

`--execute` is currently fail-closed before starting a subprocess. The non-production firmware
advertises the standard image-management service but has `CONFIG_BT_SMP=n` and no authenticated
read-only endpoint for hardware UID and monotonic boot epoch. The host also has BlueZ utilities but
no compatible hash-bound external mcumgr JSON attestation tool. Both capabilities require separate
review before the source constant can be enabled.

A future compatible tool must emit one bounded, duplicate-key-free JSON document under protocol
`autorole-external-mcumgr-json-v1`. The parser requires a fresh 256-bit challenge echo, exact
controller/peer locator, connected+bonded+authenticated+encrypted state, matching UID, non-stale
boot epoch, exactly one active confirmed slot-zero image, the expected MCUboot digest, and explicit
`mutation.requested=false` / `mutation.performed=false`. Unknown fields, truncated/non-UTF8 JSON,
duplicate keys/slots/digests and non-exact booleans fail closed. Accepted evidence binds the
manifest, response, tool and host source hashes.

Live stdout is bounded while it is drained; neither `communicate()` nor post-hoc capture-size
checking is used. Replay files are likewise read through one no-follow regular-file descriptor with
a hard `64 KiB + 1` probe. For live execution, the host opens and hashes the single-link executable,
keeps that descriptor open, executes `/proc/self/fd/N` with only that FD inherited, then rechecks
the descriptor and named path stat/hash. A replacement, unlink, rewrite, oversize response or
timeout fails closed before evidence publication. Successful evidence records both pre/post tool
snapshots and `descriptor_executed=true`.

`--replay-json` exists only for offline parser verification and is always labeled
`replay_parser_only_no_hardware_evidence`, `fake_or_replay=true` and `real_hil=false`. Injected
subprocess tests receive the same non-HIL treatment. Requested output files use create-once mode;
an existing output is never overwritten. No live BLE, hardware or network command was run while
implementing this slice.

### Release-bundle gate

Before a transport adapter is authorized, the signed HEX and its release metadata can be checked
without flashing or network access:

```bash
uv run --frozen python scripts/hardware/validate_ota_release.py \
  --artifact zephyr.signed.hex --metadata release.json \
  --current-version 1 2 0 0
```

The validator checks the artifact basename, SHA-256, byte count, MCUboot header/TLV structure and
dual-slot release budget, rejects traversal, stale versions, test keys and metadata tampering, and
emits JSON with `hardware_mutated=false`. HEX file bytes are metadata binding only; capacity uses
populated address segments. A structurally valid bundle may be `static_bundle_accepted`, but
remains `deployment_ready=false`: MCUboot's generic signature TLV does not identify its key, and
this repository has neither a trusted key registry nor cryptographic verification. Device
authorization, transfer, boot confirmation and recovery are separate gates. The optional
`--output` is create-once and refuses existing, symlink, hardlink, or input paths. The frozen
32 KiB release margin cannot be lowered; a larger margin is accepted.

## Slot-aware capacity gate

The near-1 MiB capacity search is now explicitly bound to `single_image_no_ota`; it is an
unmargined linker boundary and cannot be reused as OTA evidence. The read-only audit checks the
ELF linker usage symbol, Intel HEX address segments, MCUboot header magic, generated devicetree,
Kconfig load/footer values and an optional strict layout manifest. Missing or contradictory evidence
fails closed. It never flashes, boots or transfers an image.

With an explicit 32 KiB release margin, the current nRF52840 DK boundaries are:

| Profile/region | Raw bytes | Metadata reserve | Release budget |
| --- | ---: | ---: | ---: |
| Single image, no OTA | 1,048,576 | 0 | 1,015,808 |
| MCUboot boot partition | 49,152 | n/a | n/a |
| OTA primary slot | 483,328 | 8,192 | 442,368 |
| OTA secondary slot | 483,328 | 8,192 | 442,368 |
| Storage | 32,768 | n/a | n/a |

The current clean evidence reports 29,816 B linked/HEX for the no-OTA image, leaving 985,992 B
inside its margined budget. The OTA sysbuild reports 166,208 B linked application Flash and a
166,512 B signed HEX span, leaving 275,856 B inside the OTA budget. MCUboot uses 32,642 B of its
49,152 B partition, leaving 16,510 B. These are capacity/address-layout acceptances only: the report
always emits `deployment_ready=false`, and identifies the current signing key as the bundled test
key.

```bash
uv run --frozen python scripts/hardware/audit_slot_capacity.py \
  --build-dir /tmp/autorole-ota-sysbuild-probe \
  --layout-manifest configs/hardware/nrf52840dk_flash_layout.json \
  --release-margin-bytes 32768 \
  --output /tmp/autorole-ota-slot-audit.json
```

For a raw HEX, pass `--hex` and an explicit `--firmware-profile`. Linked-Flash-only evidence can
produce a preliminary `capacity_fit`, but cannot pass `capacity_and_layout_accepted` because its
address placement is unknown.

Before OTA can be retained, compare three explicit configurations:

1. measurement image: no OTA service, model-only energy;
2. release image with OTA compiled but normally dormant;
3. active update: transfer, Flash write, verification, reboot and recovery energy.

The OTA image must not inherit the near-1 MiB capacity boundary. Model capacity is evaluated inside
its actual primary slot, and OTA-on idle is reported separately from model inference energy.
