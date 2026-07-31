# PLAN.md

## 2026-07-31 Status

- Phase 0--2 closure is reproducible with the locked `uv` environment, Python/C++ integer goldens,
  Zephyr 3.7 builds and five verified nRF52840 targets.
- Phase 3 exploratory interfaces are in place for staged teacher/student/AutoRole/QAT training,
  direct and latent IPPO/centralized-critic replay PPO, temporal multitask pretraining, virtual
  graphs and resource-aware architecture screening. Current short runs are deliberately
  `paper_eligible: false`.
- The next compute phase is convergence-controlled repeated-seed training plus held-out dataset and
  topology families. The next physical phase is blocked only on PPK2-to-DUT/marker wiring; current
  USB enumeration is not an energy measurement.

## Phase 0: Server Validation

Goal: verify that the fresh AutoRole-Tiny tree can be installed, tested, simulated, trained
briefly, and exported on the current server.

Docker validation in this phase is static only: keep the Dockerfile and compose file
present and internally consistent, but do not rebuild the image while already working
inside the project container. Paper validation is source/content oriented; final LaTeX
compilation happens in Overleaf.

Smoke commands:

```bash
uv sync --frozen
make smoke
uv run python scripts/train_stage1_teacher.py --config configs/default.yaml --epochs 1
uv run python scripts/train_stage2_student.py --config configs/default.yaml --epochs 1
uv run python scripts/train_stage3_roles.py --config configs/default.yaml --epochs 1
uv run python scripts/export_int8.py --config configs/default.yaml --checkpoint outputs/stage3_roles.pt --out firmware/nrf52840/generated/weights_autorole.h
```

## Phase 1: Dataset Adapter Validation

- Check Intel Lab and LWSNDR preparation scripts.
- Confirm clear failure messages when raw external data is unavailable.
- Add small fixture tests before relying on real datasets.

## Phase 2: Firmware Bring-Up

- Install or document Zephyr/nRF Connect SDK.
- Build `firmware/nrf52840` for the selected board.
- Use Zephyr RTOS threads and message queues for sensor/replay, inference, radio transport,
  and role scheduler responsibilities.
- Add firmware parity tests against exported int8 weights.
- Add activation calibration to the int8 export path before hardware accuracy claims.
- Replace the first Q7 firmware requantization approximation with calibrated per-layer
  requantization once representative real data is available.

Firmware smoke commands:

```bash
python -m compileall -q src scripts
pytest -q
python scripts/calibrate_int8.py --config configs/default.yaml --steps 2 --out /tmp/autorole_activation_scales.h --json-out /tmp/autorole_activation_scales.json
g++ -std=c++17 -Ifirmware/nrf52840/include -Ifirmware/nrf52840/generated -fsyntax-only firmware/nrf52840/src/int8_nn.cpp firmware/nrf52840/src/mailbox.cpp firmware/nrf52840/src/roles.cpp firmware/nrf52840/src/debug.cpp
uv run python scripts/hardware/board_farm.py discover

export ZEPHYR_BASE="$HOME/zephyrproject-3.7/zephyr"
export ZEPHYR_SDK_INSTALL_DIR="$HOME/zephyr-sdk-0.16.8"
export ZEPHYR_TOOLCHAIN_VARIANT=zephyr
export PATH="$HOME/.local/bin:$HOME/zephyr-sdk-0.16.8/sysroots/x86_64-pokysdk-linux/usr/bin:$PATH"
west -z "$ZEPHYR_BASE" build -p always -b nrf52840dk/nrf52840 firmware/nrf52840 --build-dir /tmp/autorole_nrf52840_build -- -DAUTOROLE_NODE_ID=1 -DAUTOROLE_DEBUG_LEDS=0 -DAUTOROLE_TELEMETRY=0
```

## Phase 3: Experimental Runs

- Keep smoke artifacts under `data/processed/_smoke/` and `runs/_smoke/`; delete them after
  validation and never use them for paper statistics.
- Prepare official processed datasets under `data/processed/official/`.
- Run the first paper-quality matrix from `configs/official_runs.yaml` under
  `runs/official/<task>/<method>/seed_<seed>/`.
- Use `scripts/run_official_pipeline.py` for automated preprocessing and multi-GPU
  stage scheduling.
- Require `run_manifest.json` with `paper_eligible: true` before a result can feed paper
  figures or tables.
- Train teacher, decentralized student, and role-gated student on selected tasks.
- Compare against local-only, consensus, graph interpolation, fixed duty-cycle, and
  LEACH-like baselines.
- Generate plots for task quality, communication, energy, robustness, and role dynamics.

## Phase 4: Resource/Quality Selection

- Use exact exported parameter bytes, linked Flash sections, whole-firmware static SRAM, model
  workspace, runtime stack high-water and board p50/p95 latency as separate axes.
- Screen MLP/linear, deep-narrow recurrent, causal Conv1D/depthwise and role-conditioned
  adapter/head candidates; implement MCU int8 kernels only for candidates that survive host/task
  screening.
- Retain a Pareto set with explicit release margins. A physical-Flash edge probe is capacity
  evidence only and cannot be selected as a release model without code/radio/bootloader margin.

## Phase 5: Physical Acceptance

- Re-run uniform five-board line/star/ring/mesh/random and fault scenarios for every retained
  firmware candidate, with mailbox clearing and all-node readiness.
- After safe PPK2 wiring, require known-load and idle controls, lossless raw words, counter and
  digital-marker validation, then add absolute and idle-subtracted energy to the Pareto table.
- Evaluate direct radio only when the protocol/PHY changes candidate ordering; USB relay remains the
  controllable topology backend and is not direct-radio evidence.
