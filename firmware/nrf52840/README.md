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

## Runtime architecture

The firmware is a Zephyr RTOS application, not a bare-metal image. The current bring-up
build uses Zephyr threads and message queues to keep responsibilities separated:

- `sensor_thread`: owns replay/live sensor sampling cadence.
- `inference_thread`: consumes sensor frames, ticks the mailbox, and runs `autorole_step`.
- `radio_thread`: owns outgoing-message cadence and the future BLE, ESB, or 802.15.4
  transport callbacks.
- `scheduler_thread`: publishes the current `RoleBehavior` so sampling and inference
  rates can follow the learned role.

This is still a bring-up skeleton. Radio transport and the complete exported-weight int8
forward pass are the next firmware milestones.

## Inference and quantization status

Training is done in PyTorch. `scripts/export_int8.py` loads a PyTorch checkpoint and writes
`generated/weights_autorole.h` for the firmware. `scripts/calibrate_int8.py` runs a
representative sequence through the PyTorch model and writes
`generated/activation_scales_autorole.h`.

The firmware does not currently use TensorFlow Lite Micro; the active path is hand-written
int8/Q7 kernels with explicit parity tests against Python. `src/int8_nn.cpp` now executes
the exported local-cell structure: sensor encoder, message encoder, mean/max mailbox
aggregation, state update, role head, message head, and task head.

The current exporter performs symmetric per-tensor max-abs weight quantization and writes
one scale per tensor. The calibration script records activation ranges and emits activation
scales, but the firmware requantization is still a first Q7 approximation. Before hardware
accuracy claims, add layer-by-layer Python/C++ fixed-point parity tests and use the emitted
activation scales for calibrated requantization.

nRF52840 does not support Linux-style dynamic library loading. To control peak RAM, prefer
static Flash-resident weight blocks, role/task-selected heads, and layer-by-layer scratch
buffers. If multiple models are needed, compile them as separate const weight sections and
select among them at runtime instead of copying full models into RAM.

## OTA strategy

- Early development: flash with SWD/J-Link or USB bootloader; do not enable OTA.
- Mid-stage batch updates: enable `prj_ota.conf` and MCUboot/mcumgr.
- Final power experiments: disable active OTA service, telemetry, and LEDs.

## Zephyr 3.7 LTS toolchain in the project container

The firmware currently builds against upstream Zephyr 3.7 LTS and Zephyr SDK 0.16.8.
These commands install the toolchain under the container user's home directory, without
changing the repository tree:

```bash
python -m pip install --user --upgrade west

west init -m https://github.com/zephyrproject-rtos/zephyr --mr v3.7.0 ~/zephyrproject-3.7
cd ~/zephyrproject-3.7
west update
west zephyr-export
python -m pip install --user -r zephyr/scripts/requirements.txt

cd ~
SDK_VERSION=0.16.8
SDK_ARCHIVE="zephyr-sdk-${SDK_VERSION}_linux-x86_64.tar.xz"
SDK_URL="https://github.com/zephyrproject-rtos/sdk-ng/releases/download/v${SDK_VERSION}/${SDK_ARCHIVE}"
SHA_URL="https://github.com/zephyrproject-rtos/sdk-ng/releases/download/v${SDK_VERSION}/sha256.sum"
wget -O "${SDK_ARCHIVE}" "${SDK_URL}"
wget -O "sha256-zephyr-sdk-${SDK_VERSION}.sum" "${SHA_URL}"
grep "${SDK_ARCHIVE}" "sha256-zephyr-sdk-${SDK_VERSION}.sum" | sha256sum -c -
tar xf "${SDK_ARCHIVE}"
cd "zephyr-sdk-${SDK_VERSION}"
./setup.sh -c
./setup.sh -h
```

`./setup.sh -h` installs SDK host tools and needs the Linux `file` utility. The project
Dockerfile installs `file`; if you are in an older already-running container without it
and have root inside the container, run:

```bash
apt-get update && apt-get install -y file
```

For a normal server-side build, export:

```bash
export ZEPHYR_BASE="$HOME/zephyrproject-3.7/zephyr"
export ZEPHYR_SDK_INSTALL_DIR="$HOME/zephyr-sdk-0.16.8"
export ZEPHYR_TOOLCHAIN_VARIANT=zephyr
export PATH="$HOME/.local/bin:$PATH"
```

## Build commands

```bash
west -z "$ZEPHYR_BASE" build -b nrf52840dk/nrf52840 firmware/nrf52840
west -z "$ZEPHYR_BASE" build -b nrf52840dk/nrf52840 firmware/nrf52840 -- -DAUTOROLE_NODE_ID=3 -DAUTOROLE_DEBUG_LEDS=0 -DAUTOROLE_TELEMETRY=0
west flash
```

Board names may differ for your actual nRF52840 board. Update `BOARD` and overlay files accordingly.
