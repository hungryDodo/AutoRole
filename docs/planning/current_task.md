# Current Task

## Focus

Server-side validation and repair after replacing the repository with the AutoRole-Tiny
nRF52840 codebase.

## Status

Validation fixes are implemented, verified, committed, and pushed to `main`.
Follow-up firmware bring-up installed the Zephyr 3.7 LTS toolchain in the container user
home directory, completed Zephyr SDK host-tools setup, and verified a full nRF52840 DK
build. The firmware now uses a Zephyr-threaded runtime skeleton for sensor/replay,
inference, radio transport, and role scheduling responsibilities. The firmware int8 path
now executes exported local-cell weights with a first Q7 kernel, and activation calibration
export scaffolding is available for later calibrated parity work.

## Scope

- Restore minimal agent/planning files required by the repository workflow.
- Run all practical server-side checks: imports, configs, CLI help, unit tests, simulation,
  architecture search, staged training, int8 export, dataset-preparation behavior,
  firmware static checks, paper source/content checks, and Docker static checks.
- Fix defects found during those checks.
- Install or document the Zephyr/nRF52840 firmware build toolchain that can run inside the
  project container.
- Commit and push the final validated state.

## Result

Initial server validation completed in commit `371e39b` and follow-up planning-status
update. Firmware toolchain bring-up was verified afterward with Zephyr 3.7.0 and Zephyr
SDK 0.16.8, including SDK host-tools setup after `file` became available in the container.

## Out Of Scope For This Server Pass

- Real nRF52840 flashing or power measurements without hardware.
- Docker image rebuilds during in-container development; the Dockerfile is preserved for
  future rebuilds only.
- Local LaTeX compilation; paper sources are intended to be compiled in Overleaf.
- Real Intel Lab or LWSNDR preprocessing without raw datasets.
