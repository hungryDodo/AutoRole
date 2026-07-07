# Findings

## Skill Failures

- 2026-07-07: Required local skill path
  `.claude/plugins/cache/superpowers-marketplace/superpowers/5.0.7/skills/using-superpowers/SKILL.md`
  is unavailable in the active tree.
- 2026-07-07: Required local skill path
  `.claude/plugins/cache/planning-with-files/planning-with-files/2.35.0/skills/planning-with-files/SKILL.md`
  is unavailable in the active tree.

## Repository State

- `AGENTS.md`, `SPEC.md`, `PLAN.md`, and `docs/planning/*` were missing after the zip
  replacement. Minimal active versions were restored so future agent work has a stable
  workflow and planning record.
- ESP32 implementation work remains archived in git tag `esp32-archive-20260707`; the active
  tree should stay focused on nRF52840.

## Export Defect

- `export_model_header()` originally instantiated `AutoRoleCell` from the CLI config before
  loading the checkpoint. This failed for checkpoints trained with architecture overrides or
  NAS-selected shapes.
- The correct behavior is to load the checkpoint metadata first and instantiate the model from
  `ckpt["cfg"]` when available, falling back to the CLI config only for header-only exports
  or legacy checkpoints without config metadata.

## Data Preparation CLIs

- Missing Intel Lab and LWSNDR raw data is an expected state in a fresh checkout. The scripts
  should fail as user-facing CLIs, not with a Python traceback.
- The scripts now catch `FileNotFoundError`, print `error: ...` to stderr, and exit with code 2.

## Firmware Bring-Up

- Batch flashing needs per-node compile-time identifiers. Passing `EXTRA_CFLAGS` from
  `flash_all.sh` was not connected to the app CMake file.
- `firmware/nrf52840/CMakeLists.txt` now exposes `AUTOROLE_NODE_ID`, `AUTOROLE_DEBUG_LEDS`, and
  `AUTOROLE_TELEMETRY` as CMake cache variables and wires them into `target_compile_definitions`.
- The current firmware builds with upstream Zephyr 3.7.0 and Zephyr SDK 0.16.8 for
  `nrf52840dk/nrf52840`.
- Zephyr 3.7 uses `CONFIG_CPP=y` for C++ support; `CONFIG_CPLUSPLUS=y` is not a valid symbol
  in this build.
- Zephyr 3.7 accepts the slash-qualified nRF52840 DK board spelling
  `nrf52840dk/nrf52840`; the underscore spelling is treated as deprecated compatibility.
- SDK host-tools setup with `setup.sh -h` requires the Linux `file` utility. After `file`
  was installed manually in the container, `~/zephyr-sdk-0.16.8/setup.sh -h` completed
  successfully and the firmware rebuilt without the previous sysroot `PATH` workaround.

## Environment Limitations

- Docker image rebuild is not part of normal validation while already working inside the
  project container. Keep Dockerfile and compose checks static so the environment remains
  reproducible for future rebuilds.
- The current container user cannot run `sudo apt install` non-interactively because sudo
  requires a password.
- Paper work should focus on source/content generation locally. Final LaTeX compilation is
  handled in Overleaf, so local `pdflatex`/`bibtex` are not required for this repository
  validation pass.
