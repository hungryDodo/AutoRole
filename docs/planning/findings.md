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
- Full firmware build still requires Zephyr/nRF Connect SDK and `west`; this server currently
  lacks `west`.

## Environment Limitations

- Docker cannot be built on this server because `docker` is not installed.
- The paper cannot be force rebuilt on this server because `pdflatex` and `bibtex` are not
  installed. The committed `paper/main.pdf` remains present, but it was not regenerated here.
