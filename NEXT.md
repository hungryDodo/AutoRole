# AutoRole Next

Updated: 2026-08-30

## Current state

### Paused after repairing the pre-output affordability failure

Repository convergence, shared geometry and the common causal episode seam are complete. The seam
now covers paid pre-sense commitments, actual routed payloads, relay/listen gating, delayed
messages/ACKs, persistent resource/fault/link state, task and recovery scoring, and separate logical
and retry-inclusive transport ledgers. Including the two reviewed headroom packages, `make check`
passes `268` tests and the full host suite passes `1741` with `2` skipped.

One signed-field invocation was attempted after temporary review authorization, but it stopped in
the fit roster before publishing output because a policy combined individually legal action axes
into an unaffordable whole intent. The event task was not executed. Both packages now apply the
same frozen complete-intent battery calculation as the resource controller, and the post-fix review
returned `GO_FOR_REVIEW`. This is still not a scientific result. Their authorization fields are
relocked to `pending_independent_review/false`, so public scored APIs and runners fail closed. Work
is paused here pending owner direction; do not execute either contract, open a fresh roster,
operate a board or reconnect PPK2.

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

The implementation, deterministic acceptance tests, scientific runners and frozen train-case
contracts are complete. The signed runner had one pre-output infrastructure stop as described
above; it produced no task result. The event runner has not been executed. Neither contract is
currently authorized.

1. **Persistent signed field reconstruction:** multiple moving positive/negative events, background
   drift and resource regimes; score all nodes at every step.
2. **Persistent event-region detection/localization under faults:** event appearance/motion plus
   sensor, node and link regimes; score detection, localization, recovery delay and full work.

Both tasks use slow role/resource state every 8--16 steps and fast per-step actions controlling
sensing, compute, sleep, radio, payload, relay and hop range. Strong controls include matched direct
control, static, periodic, legal heuristic and communication ablations.

Acceptance: the paid-H3 persistent arm must beat the strongest complete legal/direct arm by at least
15% in 5/6 train cases and in aggregate, while its requested, realized and retry-inclusive transport
work, failure rate and censored latency remain non-inferior. Free causal-global and future-aware
views are diagnostic ceilings only and cannot pass admission. Removing message content or persistent
state must each remove at least 10% of the paid arm's gain. Failure closes that task without learner,
fresh evaluation or hardware work.

Verification at this pause point: signed focused `46 passed`; event focused `48 passed`;
combined focused `94 passed`; `make check` `268 passed`; full host suite
`1741 passed, 2 skipped`; both dry-runs report no writes and no scientific execution.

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
