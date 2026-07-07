# nRF52840 implementation plan

## Main platform choice

The first paper uses nRF52840 as the main homogeneous MCU platform because the research question requires many low-power wireless nodes, not one powerful node. ESP32-S3 can be a future high-capacity variant, but it is not part of the first paper's core evidence.

## Firmware path

Recommended first route: hand-written int8 kernels.

Why:

- The AutoRole Cell is small and operator-limited.
- Memory peak is easier to reason about than with a generic interpreter.
- Exported weights can be inspected as C arrays.
- Firmware parity tests can be built layer by layer.

Optional route: TFLM/LiteRT Micro if operator coverage and maintenance become more important than strict control.

## Memory budget targets

```text
weights:        < 30 KB initially
tensor arena:   avoid or keep < 32 KB if TFLM is used
mailbox:        O(max_neighbors * message_dim)
hidden state:   8-32 bytes per node state vector if int8
logs:           ring buffer, disabled in release if needed
```

## OTA/DFU

- Development/debugging: prefer wired/batch flashing first.
- Batch update milestone: enable MCUboot/mcumgr with `prj_ota.conf`.
- Final power measurement: disable active OTA service and debug telemetry.

OTA affects flash partitioning and update-time radio activity. It should not be counted as algorithm communication.

## LED/debug

LEDs are for debug only. They must be disabled in release energy measurements because LED current can dominate the low-power budget.

## Node IDs

Initial plan: compile-time `AUTOROLE_NODE_ID` via build flags for batch flashing. Later: assign ID from flash settings or a simple provisioning packet.
