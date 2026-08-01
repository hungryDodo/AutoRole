# Current Task

## Focus

Convert the completed data, CTDE, quantization and five-board plumbing into defensible comparative
evidence. The immediate work is no longer basic bring-up: it is convergence-controlled training,
held-out topology/data evaluation, board-measured operator/resource Pareto profiling and, after the
physical wiring gate, PPK2 energy measurement.

The immediate physical handoff is now concrete: use the no-solder P21 Source Meter path on node 0,
set SW6=nRF ONLY, SW9=VDD and SW10=ON, and wire PPK2 D0--D7 to Arduino D2--D9. The firmware and exact
pin table are documented in `docs/ppk2.md`. Node 0 has the verified marker image and is now the one
board without the old user-LED identity pulse; no PPK2 power output is enabled until the user
confirms the wiring and board labels.

## Current Evidence

- Five stable SEGGER serials map to node 0--4. On 2026-07-31 all five were rebuilt and flashed with
  the same trained `continuous_q7_v2` model, CMSIS-NN output tile 64, message batch 1, 64 MHz
  inference timing and one-second identity patterns `12`, `13`, `14`, `23`, `24`.
- The uniform image uses 35,456 B Flash and 14,156 B static SRAM, including 3,799 exported int8
  parameter bytes and 436 B reported model workspace. A fresh strict smoke passed line, star,
  ring, mesh, seeded random-connected, total-loss and delayed disconnect/recovery scenarios; every
  scenario cleared all five mailboxes and observed STEP/TX from every node.
- Float/QAT/export/C++ arithmetic is closed by a Python integer reference and compiled production
  golden tests. A matched three-seed deployable-profile screen currently leaves the 3,799-parameter
  baseline as the only whole-frontier quality/resource point; the roughly 100k candidates are
  architecture/training probes, not better models.
- A same-board, same-model, four-neighbor A/B measured CMSIS message batch 2 at a 33,378.5-cycle
  median versus 35,358.5 for batch 1 on the 64 MHz timing source: about 30.94 us or 5.60% lower.
  Interrupt-tail variance remains, and no energy conclusion is made before PPK2 capture.
- Indoor Fire, Industrial Fire, UCI Hydraulic and KAIST vibration adapters now preserve provenance,
  split boundaries and virtual-topology assumptions. KAIST is 93.33% positive per load split;
  balanced evaluation gives teacher/student test AUPRC 0.807/0.623, while the 24-run replay-PPO gate
  screen remains near random and does not validate learned role semantics.
- PPK2 `D9BCD57B39C3` enumerates and answers a read-only metadata request. No DUT supply or digital
  marker wire is attached, so no current, energy or role-power result is claimed.

## Active Work

1. Extend real-task training beyond short smoke budgets with early stopping and at least five seeds;
   compare IPPO, centralized-critic recurrent PPO, direct gates, continuous latent and legacy role
   baselines on identical sampled episodes.
2. Train across declared virtual graph families and evaluate held-out graph families, missing-node
   bursts and cross-graph regret. Treat this as domain randomization, not proof of convergence to an
   unknown physical topology.
3. Add MCU int8 kernels and board profiles only for operator families that survive host/task
   screening. Prioritize deep/narrow recurrent or causal temporal blocks, shared trunk plus
   role-conditioned heads/adapters, and lifetime-aware buffer reuse.
4. Reserve explicit release Flash/stack/radio margin and repeat runtime boundary probes. Tiling
   bounds activation/accumulator SRAM; it does not enlarge physical Flash or require copying the
   full weight tensor into RAM.
5. When the user connects PPK2 VOUT/GND and optional digital-marker lines to one DUT, run the known
   load/idle gate, capture lossless raw words, validate counters/markers and add measured energy as
   a Pareto axis.

## Guardrails

- Do not claim direct-radio, power, energy, role causality, final model quality or simulator fidelity
  without captured evidence for that layer.
- Keep raw datasets and disposable outputs out of tracked source paths; retain only the smallest
  useful exploratory and hardware evidence locally.
- Target about 500 lines per hand-written code file and require a responsibility split before 600.
- Keep only `main` plus the deliberate `esp32-archive-20260707` tag; do not create backup bundles or
  persistent integration branches for ordinary reversible work.
- Preserve human Git attribution and use @yuanhao-bai when referring to that contributor.
