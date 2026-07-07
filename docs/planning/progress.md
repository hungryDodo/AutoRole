# Progress

## 2026-07-07

- Archived the previous ESP32-era repository state in git tag `esp32-archive-20260707`.
- Replaced the active tree with the contents of `autorole-tiny.zip`.
- Restored Docker, compose, git-ignore, and development environment files.
- Aligned Docker with a PyTorch CUDA development image and host-network compose defaults.
- Began server-side validation of the nRF52840 AutoRole-Tiny codebase.
- Installed Python requirements and editable package in the current server environment.
- Verified config loading and overrides for the default, nRF52840 release, and experiment configs.
- Verified CLI help paths for simulation, search, training, export, and dataset preparation scripts.
- Verified Python imports for package modules.
- Ran `python -m compileall src scripts` and `pytest -q`; tests passed before the export fix.
- Ran simulation and architecture-search smoke checks successfully.
- Found int8 export failed when exporting a checkpoint trained with a different model shape than
  the CLI config.
- Fixed export to prefer the saved checkpoint config when present.
- Added a regression test covering checkpoint-shape export.
- Re-ran Python validation:
  - `python -m pip check`
  - config load and override smoke for default, nRF52840 release, and experiment configs
  - import smoke for package modules
  - CLI `--help` smoke for all scripts
  - `python -m compileall -q src scripts`
  - `pytest -q`
- Ran simulation smoke:
  - default config with `--steps 8 --monitor none`
  - small 4-node ASCII monitor run
- Ran architecture-search smoke with `--max-trials 8 --max-params 30000`.
- Ran small-model staged training smoke under `/tmp/autorole_tiny_verify` and exported an int8
  header. Verified the exported header used checkpoint dimensions `hidden_dim=8` and
  `message_dim=4`.
- Ran default-model staged training smoke under `/tmp/autorole_tiny_default_verify` and exported
  an int8 header. Verified `hidden_dim=16` and `message_dim=8`.
- Improved missing-dataset CLI behavior for Intel Lab and LWSNDR preparation scripts:
  missing raw data now exits with code 2 and a clean `error: ...` message instead of a traceback.
- Added regression tests for clean missing-dataset errors.
- Ran firmware static checks:
  - non-Zephyr C++ sources pass `g++ -std=c++17 -fsyntax-only`
  - firmware shell scripts pass `bash -n`
  - generated header macros match the default model dimensions
- Fixed nRF52840 batch-flash configuration so `AUTOROLE_NODE_ID`, `AUTOROLE_DEBUG_LEDS`, and
  `AUTOROLE_TELEMETRY` are CMake cache variables wired into compile definitions.
- Added firmware static tests covering the CMake node-ID path and batch flash script.
- Ran Docker static checks:
  - `docker-compose.example.yml` parses as YAML
  - compose keeps restart policy, host network, host IPC, GPU request, and build network
  - Dockerfile keeps the PyTorch CUDA base image and required network/debug/nRF tools
- `make check` passes with 11 tests.
- Host limitations found:
  - `west` is not installed, so full Zephyr firmware build was not run.
  - `docker` is not installed, so Docker image build was not run.
  - `pdflatex`/`bibtex` are not installed, so forced paper rebuild was not run.
- Final combined verification passed:
  - `python -m pip check`
  - `python -m compileall -q src scripts`
  - `pytest -q` with 11 tests passing
  - missing-data CLI checks for Intel Lab and LWSNDR
  - firmware non-Zephyr C++ syntax check
  - firmware shell-script syntax check
  - Dockerfile and compose static checks
  - final small-model stage3 training and int8 export smoke
- Pushed validation fixes to `origin/main` in commit `371e39b`.
