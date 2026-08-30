# AutoRole Next

Updated: 2026-08-30

## Current state

### Paused after the physical-world milestone

Repository convergence and the shared-geometry foundation are complete. The single evidence index
still validates 191 rows and 674 artifacts. The full host regression passes with `1572 passed,
2 skipped`, and the compact gate passes with `99 passed`. No scientific run or hardware action is
in progress; PPK2 remains disconnected.

The owner asked for the current work to be closed at a clean stopping point while the project goal
is reconsidered. Do not begin either task below, a new experiment, a board operation or PPK2 work
until the owner provides the next direction.

## Completed foundation

### Unify physical semantics

One `PhysicalWorld` now owns node coordinates, sensing geometry and radio geometry.
Sensing and communication edges may differ, but both must derive from the same positions and an
explicit environment. Task motion/amplitude, node background and transport use separate keyed RNG
streams. Changing radio topology must not silently relocate sensors or change the physical field.

Acceptance tests:

- the same task seed gives identical event trajectories across `N`;
- shared-node background prefixes are identical across `N`;
- changing one node's sample time cannot alter another node's field value;
- sensing distances and radio links reference the same coordinate tensor;
- topology-only interventions leave the field bit-identical;
- all selected routes are legal under `H={0,1,2,3,adaptive}`.

All acceptance properties above are now deterministic tests. The v2 runner refuses retained runs
from a dirty worktree and writes strict, exclusive JSON. Legacy v1 output is protected by a full
canonical-result digest and is not reinterpreted. Existing legacy cross-scale results remain
execution coverage; only new `shared_world_v1` results may use the coherent-geometry boundary.

## First scientific candidate after resume

### Freeze and test two primary causal tasks

This step is designed but not started.

1. **Persistent signed field reconstruction:** multiple moving positive/negative events, background
   drift and resource regimes; score all nodes at every step.
2. **Persistent event-region detection/localization under faults:** event appearance/motion plus
   sensor, node and link regimes; score detection, localization, recovery delay and full work.

Both tasks use slow role/resource state every 8--16 steps and fast per-step actions controlling
sensing, compute, sleep, radio, payload, relay and hop range. Strong controls include matched direct
control, static, periodic, legal heuristic and communication ablations.

Acceptance: a causal-global same-information reference beats the strongest legal/direct envelope by
at least 15% in 5/6 train cases with no worse aggregate sensing, compute, TX, RX/listening and
latency; removing messages or persistent state removes at least 10% of the gain. Otherwise redesign
the task/information seam before training.

## After task admission

### Representation and policy ladder

- Train one multi-dataset self-supervised backbone and supervised multitask heads on at least five
  real sources with source-specific normalization/masks and matched random/scratch controls.
- Build the fixed ladder: future-aware global → causal global → H-hop causal → large legal-local →
  tiny float → Q7 runtime → HIL.
- Distill causal teacher values/rankings into a recurrent shared local policy. Add CTDE/MARL only
  when history/actions change future value and supervised/distilled control leaves measurable
  headroom.
- Compare slow persistent state to a parameter/compute/work-matched direct controller before using
  the word role.

### Deployable model/runtime co-design

- Search only 3--5 nRF52840-feasible candidates.
- Account for tensor lifetimes, static memory, stack, fast/slow paths, conditional execution and
  kernel choice.
- Require exact Python/C++ Q7 parity and the same serialized artifact used by simulation and HIL.

### Scale and hardware closure

- Extend the admitted task/policy unchanged through `N=5,10,20,50,100,200` and unseen topology,
  task and transport seeds.
- Use one board for parity/runtime smoke, then five boards for real BLE/fault behavior, and reconnect
  PPK2 only for the final matched energy experiment.
- Close task quality, complete communication/energy, p99 latency, whole-memory/stack, recovery and
  cross-scale generalization together.

## Deferred

Robots and programmable matter remain out of scope until the fixed-node chain is complete. A later
bridge begins with chain/ring/cross/tree graph-module falsifiers before any MuJoCo, Revolve2, ARGoS
or physical robot integration.
