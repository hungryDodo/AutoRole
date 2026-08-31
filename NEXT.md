# AutoRole Next

Updated: 2026-08-31

## Current state

### Terminal at the public A-optimal acquisition boundary

Repository convergence, shared geometry and the common causal episode seam are complete. The seam
covers paid pre-sense commitments, actual routed payloads, relay/listen gating, delayed
messages/ACKs, persistent resource/fault/link state, task and recovery scoring, and separate logical
and retry-inclusive transport ledgers. After the combined-intent affordability repair and
independent pre-run review, both frozen train-only headroom contracts executed once from clean
commit `5b52751c982f9f5de862cf418e33319a36d5c5f0`.

Both tasks are terminal negative evidence. Signed paid-H3 passed `0/6`, with aggregate MSE
`0.0152975` versus `0.0148992` for the whole-arm reference envelope and failed work
non-inferiority. Event-region paid-H3 also passed `0/6`, with aggregate loss `1.274681` versus
`0.970323`, while compute, listening, route failure and prediction age also regressed. Independent
postmortems reproduced both gates and found no integrity mismatch. The two outputs are now
hash-bound in `EXPERIMENT_INDEX.jsonl`; their IDs and recipes are closed and must not be rerun.

The owner briefly resumed the project after this terminal boundary. A read-only failure decomposition
found that sensing, compute and listening were already below the whole-arm reference, while
origin/relay/planned/TX/RX/retry work was roughly `1.28--1.33x`. That motivated one new
transmission representation: a fixed public-geometry integer spatial sketch, screened directly
before any aggregation admission.

The one authorized direct tune has now run and returned `STOP_NO_DIRECT_SPATIAL_HEADROOM`. The best
candidate, `rbf6_q10_ridge64`, had aggregate MSE `0.13524535` versus `0.00898014` for the strongest
whole-arm controls, a `1406.05%` regression, and passed `0/2` cases. Its aggregation admission
remains pending/false and must not be materialized. Do not tune or rerun any of the three failed
mechanisms, open a fresh roster, train a learner, continue to Q7, operate a board or reconnect PPK2.

The bounded successor `persistent_signed_causal_kernel_filter_train_v1` has now executed exactly
once and returned `STOP_NO_CAUSAL_KERNEL_FILTER_HEADROOM`. Fit selected
`gaussian_sigma12m_q12`. On the two untouched tune cases it improved the exact same legal-local
trace over sample-hold by `42.376%` and `23.029%`, and improved task loss versus each strongest
whole-arm reference by `29.910%` and `23.029%`. Those task gains are real and same-trace, but only
`1/2` cases passed: the first case failed whole-arm work non-inferiority, while aggregate sensing,
compute, listening, idle-listen and prediction-age guards also failed. The six-case admission
roster therefore stays pending/false and unopened.

The fifth bounded recipe is now also closed. The one execution of
`persistent_signed_periodic_kernel_pareto_train_v1` returned
`STOP_NO_PERIODIC_KERNEL_PARETO_HEADROOM`. It fixed `gaussian_sigma12m_q12`, used the low-work
periodic scalar trace and repaired every aggregate sensing/listening/age failure from the previous
legal-local trace. Pooled task gain versus strongest complete references was `25.836%`, but only
`4/6` cases cleared the frozen `15%` threshold; the misses were `1.125%` and `10.652%`. The exact
932-domain roster is consumed. Do not rescue it with cadence, kernel, threshold or seed changes,
and do not open admission, learner, fresh, Q7, board or PPK2 stages.

The read-only decomposition and repository-wide duplicate-mechanism audit are now complete. The
two misses point to reporter coverage/value instability rather than another kernel choice, and no
existing A-optimal/covariance-based public-geometry acquisition implementation was found. The
smallest new falsifier is therefore implemented as
`persistent_signed_public_a_optimal_kernel_train_v1`.

The candidate freezes a deterministic `8 epoch x 4 reporter` table from public positions and a
fixed Q12 covariance model before any task, fault, resource or transport outcome exists. It sends
no assignment messages, gives nonreporters no scout probes, and keeps
`gaussian_sigma12m_q12` unchanged. Its envelope contains eight complete controls: matched-direct,
fit-selected static, periodic and legal-local acquisition, each with sample-hold and the same fixed
kernel. Two new fit cases and six new screen cases pass topology-only connected/H<=3 readiness.

The authorized screen has now completed and returned
`STOP_NO_PUBLIC_A_OPTIMAL_ACQUISITION_HEADROOM`. Its fixed kernel improved the exact candidate
trace over sample-hold by `45.174%`, but the public reporter table passed `0/6` cases against the
strongest complete controls. Aggregate candidate MSE was `0.0258436` versus `0.00753871`, a
`242.812%` regression, and latency-failure and prediction-age guards also failed. The retained
856,201-byte result has SHA-256
`0f70fcf95a45ccfd341e1e6f72c4fed09d2e9b46d089d4368d1d0e5928732857`; its strict JSON,
provenance, fit selection, complete arm roster, same-trace joins and gate were independently
recomputed without mismatch.

This exact public A-optimal schedule is consumed and closed. Its PASS-only paid dynamic-assignment
continuation must not open, and the failed screen cannot be rescued by changing covariance noise,
reporter quota, cadence, kernel, thresholds or seeds. No immediate software experiment is
authorized. Pause for owner review; any later successor must begin with a new, train-only,
mechanistically distinct information/value hypothesis and a new contract. Learner, fresh roster,
Q7, boards and PPK2 remain closed.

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

## Closed first scientific candidates

### Train-only paid-H3 headroom results

The implementation, deterministic acceptance tests, scientific runners and frozen train-case
contracts are complete, and both retained train-only runs ended in `STOP`:

1. **Persistent signed field reconstruction:** multiple moving positive/negative events, background
   drift and resource regimes; score all nodes at every step.
2. **Persistent event-region detection/localization under faults:** event appearance/motion plus
   sensor, node and link regimes; score detection, localization, recovery delay and full work.

The signed task still shows a gap between the privileged causal-global-union diagnostic
(`0.0097270` MSE) and the strongest whole-arm envelope (`0.0148992`). That is a narrowly scoped
information-access clue, not an admitted controller: free centralized telemetry is unaccounted and
the tested paid-H3 persistent rule was worse than the envelope. Any future signed-task work must be
a genuinely new, same-information, fully paid acquisition/value mechanism; adjacent threshold,
lease or cadence tuning of the closed rule is not admissible.

The event task has no corresponding causal-observability clue: causal-global-union loss
(`0.227026`) was worse than the paid candidate (`0.212447`) and the reference envelope
(`0.161721`). Park this task/decoder family unless a new train-only task formulation independently
demonstrates same-cut causal headroom.

The bounded successor was `persistent_signed_step_end_spatial_sketch_train_v1`. It did not reuse
the consumed 610xx/710xx rosters or the closed paid-H3 contract. Its first slice provides
a fixed integer codec, a physical one-hop rooted tree and an engineering-only causal step-end
projection. The implementation is deliberately cross-step store-and-forward because the shared
episode exposes a child delivery to policy code only on the next step; transparent same-step relay
rewriting is not silently assumed. All ten frozen cases pass connected/H<=3 topology preflight.
The generic fold cannot issue scientific evidence. The direct screen instead bound three fixed
public-geometry decoders to evaluator-issued capabilities, fully paid same-cut controls and exact
whole-arm task/work rows. Its dry-run is topology-only. The former 823 tune bundle was retired after
an unretained development-test touch and replaced by unused 873-domain seeds. The formal screen
returned `STOP`: `rbf6_q10_ridge64` was `1406.05%` worse than the whole-arm controls and passed
`0/2`. This closes the three fixed direct representations and permanently blocks the frozen
aggregation admission; it does not establish that all spatial representations are impossible.

## Only after a future task admission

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
