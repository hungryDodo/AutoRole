# Current Task

## Focus

Turn the now-complete five-board USB-relay baseline into a measured learning/deployment loop:
add safe PPK2 acquisition, select datasets and task stages from evidence, compare simulation
backends without preselecting ns-3, and connect host training/quantization to repeatable nRF52840
tests.

## Current Evidence

- Five stable J-Link serials are registered as node 0--4. All five targets build, recover, flash,
  verify, boot, execute the shared integer model, and exchange messages through the host relay.
- The physical marker is a 200 ms pulse every 1,000 ms with two-LED codes `12`, `13`, `14`,
  `23`, and `24`; the same node/code identity is present in serial telemetry.
- Five-node line, star, ring, mesh, seeded random-connected, total-loss, 100 ms delay,
  disconnect, and recovery scenarios passed on 2026-07-31.
- PPK2 serial `D9BCD57B39C3` enumerates independently of the five probes. Read-only metadata is
  available on its primary VCOM port, but no DUT power lead or digital channel is connected yet;
  no current or energy result is claimed.
- The host currently has no raw datasets at the documented candidate roots. Public datasets will
  be fetched automatically where licensing permits; manual steps will be requested only when a
  login, click-through agreement, or private source blocks automation.

## Active Work

1. Add a safe, testable PPK2 discover/metadata/trace entry point with power-changing operations
   opt-in, then define DUT and digital-marker wiring acceptance checks.
2. Compare the pure-Python backend with lightweight event simulation, protocol-level simulation,
   and firmware emulation using training throughput, fault control, trace compatibility, and
   calibration value as decision criteria. ns-3 and Renode are candidates, not requirements.
3. Select a primary task/dataset pair plus external validation data, record provenance and
   licenses, automatically download available sources, and run minimal loader/task baselines.
4. Turn teacher, student, CTDE critic, decentralized actor, QAT, and deployment checks into an
   evidence-gated multi-stage experiment rather than independent smoke commands.
5. Continue capacity and memory scheduling experiments only where they measure Flash, static and
   peak SRAM, stack, scratch, latency, and eventually PPK2 energy together.

## Guardrails

- Do not claim direct-radio, power, energy, model-quality, or simulator fidelity without captured
  evidence for that layer.
- Keep raw datasets and disposable smoke outputs outside tracked source paths.
- Keep each implementation group independently testable; target about 500 lines and require a
  responsibility split before any hand-written code file exceeds 600 lines.
- Keep only `main` plus the deliberate `esp32-archive-20260707` tag; do not create backup bundles
  or persistent integration branches for ordinary reversible work.
- Preserve verified human Git attribution and use @yuanhao-bai when referring to that contributor.
