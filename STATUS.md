# AutoRole Status

Updated: 2026-08-31

## Executive state

AutoRole has substantial simulator, data, int8-runtime and nRF52840 engineering evidence, but it
does **not** yet have the single legal-local, cross-scale, task-and-resource result needed for an
A-class paper. The central gap is no longer basic plumbing: it is converting same-information
causal headroom into a stable local policy on a physically coherent task, then carrying the exact
policy and Q7 artifact through runtime and hardware.

The repository converged from hundreds of one-shot contracts/tests and more than 27,000 lines
of default planning into this status, `OPERATING_RULES.md`, `NEXT.md` and one experiment index. A
recoverable pre-convergence snapshot exists outside the repository; no scientific raw result is to
be discarded by cleanup.

The unified index now contains 197 evidence/run rows, including all previously retained terminal
contracts, 32 historically unindexed campaigns and the six post-convergence headroom runs. It
binds 680 unique artifacts plus their configs by SHA-256 and byte size (`252,172,570` referenced
bytes; index SHA-256
`9caebb72f974a169007d6a34a39e5ebc1459af24eacf10a597685091d30eda1f`). The old 74-version
terminal-registry chain is retired and is no longer an execution gate.

Repository convergence and the first two post-convergence engineering slices are closed. The first
added an opt-in physical-world v2 path in which coordinates, field correlation and geometric radio
candidates share one immutable source. The second added a shared causal episode with paid sensing,
persistent resource/fault/link tapes, actual payload routing, capacity-gated relay forwarding,
delayed messages/ACKs, full task/recovery scoring and separated logical versus retry-inclusive
transport ledgers. Two bounded train-only headroom packages then ran once on that seam: persistent
signed-field reconstruction and persistent event-region detection/localization. Both froze paid-H3
primary arms, strong whole-arm controls, fit/admission separation, full denominators, message and
persistence ablations, and separate requested/realized/transport accounting. Their earlier
combined-action affordability defect was repaired and independently reviewed before the retained
runs; it did not contaminate either published result.

Both scientific gates returned terminal `STOP`. The signed-field candidate passed `0/6` cases and
had mean MSE `0.0152975` versus `0.0148992` for the strongest whole-arm references, a `2.6737%`
regression with aggregate work non-inferiority also failing. Its privileged, unaccounted
causal-global-union diagnostic reached `0.0097270`, so information exists at the free centralized
ceiling, but the current paid-H3 persistent acquisition rule did not convert it into system value.
The event-region candidate also passed `0/6`: aggregate loss was `1.274681` versus `0.970323`, a
`31.367%` regression, and compute, listening, route-failure and prediction-age gates failed. Its
free causal-global-union diagnostic was worse than both the paid arm and the reference envelope.

Three independent read-only audits reproduced the signed and event gates from the retained rows,
checked strict finite JSON, full denominators, case/arm pairing, config and commit identity, and
found no mismatch. No learner, fresh roster, Q7 continuation or hardware activity was opened.
PPK2 remains disconnected.

The owner then authorized one bounded successor screen. Failure decomposition showed that the
signed candidate's remaining gap was concentrated in transport work, so the selected mechanism was
a paid integer spatial sketch with a possible later cross-step application-layer aggregation stage.
The direct sufficiency screen executed once and also returned terminal
`STOP_NO_DIRECT_SPATIAL_HEADROOM`: the best fixed candidate, `rbf6_q10_ridge64`, had aggregate MSE
`0.13524535` versus `0.00898014` for the strongest whole-arm controls, a `1406.05%` regression,
and passed `0/2` tune cases. Aggregation admission therefore remained unopened.

Work resumed on one narrower, non-duplicate signed-task hypothesis: keep the strongest legal-local
one-byte acquisition trace exactly fixed and replace only the sink's sample-hold decoder with a
public-geometry Q12 Gaussian innovation state update. The one authorized tune selected
`gaussian_sigma12m_q12` and produced strong task-only gains: `42.376%` and `23.029%` versus the
same trace decoded by sample-hold (`36.961%` aggregate), and `29.910%` and `23.029%` versus each
case's strongest whole-arm task reference (`27.701%` aggregate). It nevertheless passed only
`1/2` cases. The first case failed whole-arm work non-inferiority, and aggregate sensing, compute,
listening, idle-listen and prediction-age guards failed. The terminal decision is therefore
`STOP_NO_CAUSAL_KERNEL_FILTER_HEADROOM`. This is positive evidence for the fixed causal integer
decoder, not system admission. The exact legal-local acquisition-plus-kernel recipe is closed;
its six-case admission, learner, fresh roster, Q7 continuation and hardware stages remain unopened.

The final bounded successor addressed that acquisition-cost diagnosis directly. It kept
`gaussian_sigma12m_q12` fixed and applies it to the lower-work
`periodic_round_robin_same_cut` scalar trace on two new fit cases and six new train-only screen
cases. The complete gate compares the candidate with the exact same-trace sample-hold decoder and
all four whole-arm controls, requires `15%` case/aggregate task gains, at least `5/6` passing cases,
Pareto non-domination, and at most `0.60x` of the legal-local trace's aggregate sensing/listening
work without worse p99 prediction age. It returned `STOP_NO_PERIODIC_KERNEL_PARETO_HEADROOM`.
Aggregate MSE improved `34.541%` versus same-trace sample-hold and `25.836%` versus the strongest
complete per-case references; all repair ratios and aggregate Pareto checks passed. Only `4/6`
cases cleared the casewise threshold, however, because the two misses improved just `1.125%` and
`10.652%`. The result is valid mixed evidence, but not task admission. Learner, fresh, Q7 and
hardware remain closed.

Read-only decomposition of the two unstable cases then isolated reporter coverage/value as the
next falsifiable boundary. The resulting
`persistent_signed_public_a_optimal_kernel_train_v1` screen replaced the node-index periodic
schedule with a deterministic public-geometry A-optimal reporter table while keeping the fixed
sigma-12 Q12 kernel. After one pre-publication Q7 boundary failure was mechanically repaired, the
train-only screen completed from clean commit `e4639b6` and returned terminal
`STOP_NO_PUBLIC_A_OPTIMAL_ACQUISITION_HEADROOM`. The decoder improved the candidate's exact
same-trace sample-hold MSE by `45.174%`, but the candidate passed `0/6` cases: aggregate MSE was
`0.0258436` versus `0.00753871` for the strongest whole-arm references, a `242.812%` regression.
Latency failure rate and p99 prediction age also regressed. Independent reconstruction verified
all 80 result rows, the `5x2` fit, `8x6` control roster, full denominators, same-trace bindings and
gate with zero mismatch. The exact A-optimal recipe is closed; its PASS-only paid dynamic
assignment continuation did not open.

## What is established

### Simulator and accounting

- The event-network and causal-mesh paths model route execution, retry-inclusive TX byte-hops, RX
  byte-hops/listening airtime and latency with deterministic/keyed transport support.
- Scale execution has reached `N={5,10,20,50,100}` and `H={0,1,2,3,adaptive}` on ring and
  random-connected graphs. This proves execution coverage, not a learned cross-scale policy.
- Cross-arm RNG and full-Q/action-mask defects found during earlier studies have been repaired in
  reusable seams.
- The new `shared_world_v1` path generates node-keyed metre coordinates, a prefix-stable latent
  field and radius-based radio candidates from the same world. Physical link distances and the
  coordinate hash survive into the event-network scenario. Tests cover `N=5..200`, topology-only
  interventions, query-order independence and `H={0,1,2,3,adaptive}` route legality.
- The new causal episode enforces one all-node pre-sense commitment before any current truth is
  read. It returns only actor-safe receipts during execution; fault, delivery, ACK, harvest and
  full accounting rows remain sealed until every episode action has committed.
- Relay admission is a per-packet continuous path prefix. A rejected upstream relay cannot reserve
  downstream capacity, retry attempts do not multiply logical resource credits, and unreachable or
  outside-horizon requests settle as zero logical work rather than invalidating an episode.
- Persistent signed-field/event-region tapes, sensor/node/link faults, resource/harvest regimes and
  censored recovery scoring now share the same world, node roster, causal clock and manifest-bound
  configuration. Battery units remain abstract action credits, not calibrated physical energy.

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
- The two new shared-world tasks did not admit a learner: the signed task retains only a
  privileged observability gap, while the event task lacks even a useful causal-global-union
  diagnostic under its frozen decoder. Neither result supports a persistent-role claim.
- The three fixed direct spatial-sketch candidates all failed the frozen train-only sufficiency
  screen. This closes those representations under the frozen acquisition/transport recipe, not
  every possible spatial representation. Aggregation admission was never opened, and no learner or
  deployment stage exists for this route.
- The causal kernel-filter tune established decoder-level task benefit but not whole-system value.
  It passed only `1/2` cases and failed aggregate sensing, compute, listening, idle-listen and
  prediction-age guards. Its five-millisecond decode margin is not wall-clock validated, and the
  closed tune does not authorize admission or deployment.
- Moving the fixed kernel to the lower-work periodic trace repaired those aggregate costs and
  produced a `25.836%` pooled gain versus strongest complete references, but the improvement was
  not case-stable: only `4/6` cases cleared `15%`. This remains below the frozen task-admission
  standard and does not authorize a learner or deployment continuation.
- The public A-optimal reporter schedule failed its train-only screen `0/6`. It improved its own
  sample-hold trace but was far worse than matched-direct/static kernel controls, so public
  covariance coverage did not identify task-valuable reporters under the frozen physical task.
  This closes that exact table and does not authorize paid dynamic assignment, a learner or
  deployment.
- Several apparent gains depended on current global truth, future labels, sample-hold shortcuts or
  weak controls. Reporter selection, local thresholds, low-rank action factorization, synchronized
  predictors, harmonic decoding, slow resource modes and fixed relay leases all have terminal
  negative evidence under their tested semantics.
- Retained legacy synthetic tasks still do not consistently share one physical coordinate system;
  their results remain execution/coverage evidence only. The new v2 world and episode seams fix the
  implementation boundary, but they have not yet produced an admitted scientific task result.
  Radio loss, airtime and propagation are still protocol-level synthetic abstractions, not a
  calibrated RF model.
- The same policy/config/Q7 artifact has not yet been carried through the complete oracle-to-HIL
  ladder.
- There is no matched five-board + PPK2 task/communication/energy Pareto result and no N=200 result.

## Latest terminal evidence

- Persistent signed periodic-kernel Pareto train-only screen:
  `STOP_NO_PERIODIC_KERNEL_PARETO_HEADROOM`. The fixed sigma-12 Q12 kernel improved pooled MSE by
  `34.541%` versus same-trace sample-hold and `25.836%` versus strongest complete references. All
  aggregate sensing/listening repair and Pareto checks passed, but only `4/6` cases cleared the
  required `15%`; the two misses were `1.125%` and `10.652%`. Raw result SHA-256:
  `5c421a4b4367420f269b6ddbecb09582166b23e39014286ac8be9d98f3e4d49f`.
- Persistent signed causal kernel-filter train-only tune:
  `STOP_NO_CAUSAL_KERNEL_FILTER_HEADROOM`. The selected `gaussian_sigma12m_q12` decoder improved
  the exact same legal-local trace over sample-hold by `36.961%` in aggregate and beat the
  strongest whole-arm task references by `27.701%`, but only `1/2` cases passed and aggregate
  sensing, compute, listening, idle-listen and prediction-age guards failed. Admission remained
  unopened. Raw result SHA-256:
  `1c53b23beaa63b075b84b40792b84f7f18697b71c69dd78370e0927a4adfe114`.
- Persistent signed direct spatial-sketch train-only tune:
  `STOP_NO_DIRECT_SPATIAL_HEADROOM`. The best fixed candidate, `rbf6_q10_ridge64`, passed `0/2`;
  aggregate MSE was `0.13524535` versus `0.00898014` for the strongest whole-arm controls, a
  `1406.05%` regression. Aggregation admission remained unopened. Raw result SHA-256:
  `9a4828e22841e2c6d61b3ee93ccf0ff7cf23bab9385f833b045dcb6cd3902af4`.
- Persistent signed paid-H3 train-only headroom:
  `completed_stop_no_paid_h3_headroom`. The candidate passed `0/6`, regressed `2.6737%` in aggregate
  task loss and failed aggregate work non-inferiority. Message content and persistence have value
  inside the failed mechanism, but their frozen attribution gate did not pass. Raw result SHA-256:
  `bae0a1a5d000b042d8df509f5a1a699815f999a8af37c2c39dfedfc80316bd7f`.
- Persistent event-region paid-H3 train-only headroom:
  `completed_stop_no_paid_h3_headroom`. The candidate passed `0/6`, regressed `31.367%` in aggregate
  primary loss and failed compute/listening/failure/age guards. Raw result SHA-256:
  `f9fc189257358ceed498b2ad077d47f5c8ca3c867d2aa584fb804bf2e344ef96`.
- DSADS design-only source weighting:
  `STOP_DSADS_TARGET_GRADIENT_WEIGHTING_NO_DESIGN_LOSO_GAIN`. Real multi-source initialization
  improved random pretraining by `4.05%` and scratch by `5.68%`, but aligned weighting was `0.89%`
  worse than uniform real pretraining and slightly worse than the deranged-target control. DSADS
  subjects 6--8 remain unopened for outcome evaluation.
- Last internal-review artifact: `AutoRole_internal_review_latest_20260831.zip`. It was generated
  from the earlier paused commit, contains that commit's unified-index evidence plus code/documents,
  and is verified independently at delivery rather than embedding a circular self-hash here.
- Pre-convergence unmerged-work snapshot (outside the repository):
  `/home/dodo/projects/AutoRole_preconvergence_unmerged_20260830.tar.gz`, SHA-256
  `680c66c773b462ee81195da886d092db46663a3cb01f7844233fc8928ea2d32b`
  (`385,764,272` bytes; full tar integrity check passed).

## Claim boundary

The current defensible claim is that AutoRole has a capable experimental stack and has isolated
several information/actionability bottlenecks. It cannot yet claim autonomous persistent roles,
general cross-dataset transfer, real-mesh energy Pareto, or robot/programmatic-matter generality.
