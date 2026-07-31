# Current Task

## Focus

Move from the now-closed hardware/data/plumbing baseline to comparative learning evidence: connect
the strict teacher→student→AutoRole→QAT warm start and the first recurrent MAPPO loop to real
tasks, then rank model/role/communication choices by resource-quality Pareto evidence before final
five-board and PPK2 validation.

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
- Intel Lab and LWSNDR are downloaded outside the repository at
  `/home/dodo/projects/datasets`, hash-verified and loader-tested. EN54 Indoor Fire and Industrial
  Hall still require one manual Mendeley `Download All`; their paths and schema gates are recorded.
- A strict four-stage checkpoint DAG now validates task, seed, data, split, config-chain, parent
  hash and state shape. A 32-step real LWSNDR teacher/student/AutoRole/QAT chain completed.
- The centralized critic is permutation-invariant and variable-node. A three-seed recurrent MAPPO
  continuous-gate toy smoke improved mean return from 0.718 to 0.829 and beat the 0.75 fixed-gate
  baseline for every seed; it is algorithm plumbing evidence, not a task-quality result.

## Active Work

1. Connect RMAPPO rollout to the causal fast sensor/network environment and establish IPPO,
   RMAPPO-no-role and continuous-role task comparisons on synthetic, Intel and LWSNDR.
2. Add blocked history guard gaps for official Intel windows and finish the EN54/Industrial Hall
   adapters after their one-time manual downloads.
3. Add a lightweight detailed event/trace-replay backend only for queue/ACK/retry acceptance and
   calibrate it against ns-3, Renode and board traces where protocol details change ranking.
4. After the DUT and marker wires are attached, validate PPK2 counter continuity and phase markers,
   then collect current/energy; no measurement is attempted before that wiring gate.
5. Continue architecture, tile and capacity sweeps with task quality, Flash, peak SRAM, stack,
   p50/p95/p99 latency and energy as joint axes.

## Guardrails

- Do not claim direct-radio, power, energy, model-quality, or simulator fidelity without captured
  evidence for that layer.
- Keep raw datasets and disposable smoke outputs outside tracked source paths.
- Keep each implementation group independently testable; target about 500 lines and require a
  responsibility split before any hand-written code file exceeds 600 lines.
- Keep only `main` plus the deliberate `esp32-archive-20260707` tag; do not create backup bundles
  or persistent integration branches for ordinary reversible work.
- Preserve verified human Git attribution and use @yuanhao-bai when referring to that contributor.
