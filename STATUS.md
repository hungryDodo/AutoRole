# AutoRole Status

Updated: 2026-08-30

## Executive state

AutoRole has substantial simulator, data, int8-runtime and nRF52840 engineering evidence, but it
does **not** yet have the single legal-local, cross-scale, task-and-resource result needed for an
A-class paper. The central gap is no longer basic plumbing: it is converting same-information
causal headroom into a stable local policy on a physically coherent task, then carrying the exact
policy and Q7 artifact through runtime and hardware.

The repository is converging from hundreds of one-shot contracts/tests and more than 27,000 lines
of default planning into this status, `OPERATING_RULES.md`, `NEXT.md` and one experiment index. A
recoverable pre-convergence snapshot exists outside the repository; no scientific raw result is to
be discarded by cleanup.

The unified index now contains 191 evidence/run rows, including all previously retained terminal
contracts and 32 historically unindexed campaigns. It binds 674 unique artifacts plus their
configs by SHA-256 and byte size (`247,212,268` referenced bytes; index SHA-256
`228925f4e1f3911447ef10b7f2aefbf42bfef5eb82549c4e4bc653616fcda5f4`). The old 74-version
terminal-registry chain is retired and is no longer an execution gate.

Repository convergence is complete enough for a clean handoff. The broad host regression passes
with `1546 passed, 2 skipped`; the compact gate passes with `73 passed`; and the firmware
static/direct-radio subset passes with `14 passed`. A native Zephyr firmware rebuild was not
repeated because `cmake` is absent from this workstation environment; this is an environment
verification gap, not a recorded firmware failure. Work is paused pending owner direction, with no
new experiment or hardware activity authorized.

## What is established

### Simulator and accounting

- The event-network and causal-mesh paths model route execution, retry-inclusive TX byte-hops, RX
  byte-hops/listening airtime and latency with deterministic/keyed transport support.
- Scale execution has reached `N={5,10,20,50,100}` and `H={0,1,2,3,adaptive}` on ring and
  random-connected graphs. This proves execution coverage, not a learned cross-scale policy.
- Cross-arm RNG and full-Q/action-mask defects found during earlier studies have been repaired in
  reusable seams.

### Real data

At least five source-bound real sensor datasets have working adapters or training paths:

| Dataset | Native view used | Current evidence boundary |
|---|---|---|
| OPPORTUNITY | synchronized wearable/body sensors | target-aware selection has headroom; legal additive selectors failed |
| Intel Lab | 54 environmental motes on reset-safe UTC bins | calibration works; event-trigger family closed |
| MetroPT-3 | compressor telemetry | multi-dataset training source; no physical peer topology claim |
| PAMAP2 | hand/chest/ankle IMUs | compute/timing/modality headroom studied; dynamic legal routes closed |
| WESAD | wrist E4 accelerometer | repo-defined held-subject transfer positive only after low-budget adaptation |
| UCI Hydraulic | six native pressure channels | multi-source training source; no measured radio topology |
| DSADS | five synchronized body-site IMUs | real pretraining helps; target-gradient source weighting failed |
| MHEALTH | three synchronized body-site IMUs | richer compute helps; dynamic exact-K1 allocation failed its gate |

Multi-dataset infrastructure supports shared/private controls, gradient diagnostics, task tokens,
family subtrunks and held-target adaptation. The evidence is mixed: WESAD showed a bounded positive
adaptation result, while once-only Intel transfer and several universal-sharing mechanisms were
negative. There is no broad target-independent transfer claim.

### Deployment feasibility

- Python integer and compiled nRF52840 paths have demonstrated exact Q7 agreement on retained
  controller traces.
- Selected runtime candidates fit the device and have sub-20 ms evidence; the strongest retained
  split controller reached roughly `0.57 ms` p95 in its bounded runtime test.
- Five boards and PPK2 exist, but current measurements are not matched to an admitted final task and
  policy. PPK2 remains disconnected; hardware is inactive.

## What is not established

- No legal-local learned policy has captured a material, stable fraction of causal teacher
  headroom while matching strong static/direct controls and all relevant work axes.
- Several apparent gains depended on current global truth, future labels, sample-hold shortcuts or
  weak controls. Reporter selection, local thresholds, low-rank action factorization, synchronized
  predictors, harmonic decoding, slow resource modes and fixed relay leases all have terminal
  negative evidence under their tested semantics.
- Existing synthetic tasks do not consistently share one physical coordinate system between field
  correlation and radio topology. In the retained scale benchmark, sensing positions and the radio
  graph are generated independently; common node IDs can move when `N` changes, and the topology
  distance field mixes Euclidean, unit-edge and reciprocal-weight meanings before the event network
  drops it. This blocks physical interpretation of topology and cross-`N` effects; the affected
  results remain execution/coverage evidence only.
- The same policy/config/Q7 artifact has not yet been carried through the complete oracle-to-HIL
  ladder.
- There is no matched five-board + PPK2 task/communication/energy Pareto result and no N=200 result.

## Latest terminal evidence

- DSADS design-only source weighting:
  `STOP_DSADS_TARGET_GRADIENT_WEIGHTING_NO_DESIGN_LOSO_GAIN`. Real multi-source initialization
  improved random pretraining by `4.05%` and scratch by `5.68%`, but aligned weighting was `0.89%`
  worse than uniform real pretraining and slightly worse than the deranged-target control. DSADS
  subjects 6--8 remain unopened for outcome evaluation.
- Internal review recovery artifact:
  `AutoRole_internal_review_latest_20260826.zip`, SHA-256
  `5b38fca525b8f65a66be8600b0fc50ad74e0628ce2b87cb1eb2003901b354cec`.
- Pre-convergence unmerged-work snapshot (outside the repository):
  `/home/dodo/projects/AutoRole_preconvergence_unmerged_20260830.tar.gz`, SHA-256
  `680c66c773b462ee81195da886d092db46663a3cb01f7844233fc8928ea2d32b`
  (`385,764,272` bytes; full tar integrity check passed).

## Claim boundary

The current defensible claim is that AutoRole has a capable experimental stack and has isolated
several information/actionability bottlenecks. It cannot yet claim autonomous persistent roles,
general cross-dataset transfer, real-mesh energy Pareto, or robot/programmatic-matter generality.
