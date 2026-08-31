# Progress Compatibility Log

This concise log exists only for compatibility with the older startup workflow. Durable project
state remains in [`../../STATUS.md`](../../STATUS.md), and retained experiments remain in
`EXPERIMENT_INDEX.jsonl`.

- 2026-08-30: Began the shared-geometry `PhysicalWorld` implementation after completing a
  read-only audit of field, topology and event-network semantics.
- 2026-08-30: Completed the opt-in `shared_world_v1` simulator path. Coordinates and full field
  prefixes are exact through `N=200`; radio edges use the same metre coordinates and survive into
  event-network provenance; all H=0/1/2/3/adaptive routes are checked. Verification: the dedicated
  suite passed 26 tests, `make check` passed 99 tests, and the full suite passed 1572 tests with
  2 skipped.
- 2026-08-30: Closed the milestone without starting a scientific run. Legacy v1 retains its exact
  canonical result digest, the v2 runner refuses dirty retained runs and pre-existing outputs, and
  PPK2/hardware remain unused. Work is paused pending owner direction.
- 2026-08-30: Resumed software work after owner direction. Froze the next implementation boundary:
  paid pre-sense decisions, actual routed payloads, relay/listen gating, delayed ACK visibility,
  persistent resource/fault tapes and task/work scoring shared by two physical-world tasks. No
  experiment, learner or hardware run has started.
- 2026-08-30: Completed the shared causal episode seam. All nodes pass combined resource/battery
  preflight before any current truth is read; policy calls receive only outcome-free receipts;
  evaluator truth remains sealed until episode completion. Relay capacity is admitted as a
  continuous path prefix, unreachable requests settle with zero logical work, and result types
  enforce exact causal-context/resource/logical/physical ledger joins.
- 2026-08-30: Verification passed: focused shared-task suite `75 passed`; compact `make check`
  `174 passed`; full host regression `1647 passed, 2 skipped`; `git diff --check` clean. The only
  first full-suite failure was a 609-line test file, which was split by responsibility before the
  passing rerun. No experiment/index row or hardware evidence was created. Work is paused here.
- 2026-08-30: Resumed at the owner-defined experimental objective. Began two bounded train-only
  causal-global headroom implementations on the shared episode: signed-field reconstruction and
  event-region detection/localization with recovery scoring. Scientific execution remains blocked
  on deterministic tests and independent review; learner, fresh evaluation and hardware remain off.
- 2026-08-30: Froze the signed-field headroom package with a paid-H3 persistent primary, fixed
  node-0 consumer, matched direct/static/periodic controls, and the retained current-local Q7
  delta/age control (`delta=31`, refresh `12`, gap `6`, cap `6`). Its fit-only static selector uses
  five predeclared grids; free causal-global and future-aware views are diagnostics only. Focused
  verification passed `40` tests and the dry-run reported `scientific_run=false` with no writes.
- 2026-08-30: Froze the event-region package with full presence/region/IoU/center/recovery
  denominators and the retained S8-style node-local delayed-ACK posterior plus age-bounded reprobe
  control (`trigger=6`, maximum gap `8`). Message ablation replays the exact paid arm and masks only
  delivered content. Focused verification passed `35` tests and the dry-run reported ready while
  keeping scientific execution, learner, fresh data and hardware false.
- 2026-08-30: Independent first-P0 review returned `GO_FOR_REVIEW` for both packages. Final compact
  verification passed `249` tests; the full host suite passed `1722` with `2` skipped; compile and
  `git diff --check` passed. No actual scientific run, output artifact or index row was created.
  Work is paused at this reviewed pre-execution boundary.
- 2026-08-30: After temporary review authorization, the first signed-field invocation stopped in
  its fit roster before publishing output. Each power-action axis passed its mask, but the combined
  sensing/compute/radio/listen request exceeded the remaining logical battery. The event task was
  not executed; this is an infrastructure failure, not a scientific result.
- 2026-08-30: Closed the combined-action defect in both task packages. Every recomputed arm now
  prices its complete requested `PowerIntent` against its own previous successfully committed
  request and the frozen cost model. An unaffordable request falls back to sleep only when that
  transition is affordable, and intent history advances only after the all-node power commit.
- 2026-08-30: Post-fix verification passed `94` combined focused tests, `make check` passed `268`,
  and the full host suite passed `1741` with `2` skipped. Independent review returned
  `GO_FOR_REVIEW`; both canonical contracts were relocked to
  `pending_independent_review/false`. No retained output, experiment-index row, learner, fresh
  evaluation or hardware action was created. Work is paused.
- 2026-08-30: Reauthorized only the two reviewed train-only contracts, reran the focused authority
  fixtures, and committed the exact executable tuple as
  `5b52751c982f9f5de862cf418e33319a36d5c5f0`. Both dry-runs remained write-free; no learner,
  fresh roster or hardware path was enabled.
- 2026-08-30: Executed the signed paid-H3 headroom contract once. It returned `STOP`: `0/6` cases
  passed, candidate mean MSE was `0.0152975` versus `0.0148992` for the strongest whole-arm
  references (`-2.6737%` gain), and aggregate work non-inferiority failed. The retained result is
  448,584 bytes with SHA-256
  `bae0a1a5d000b042d8df509f5a1a699815f999a8af37c2c39dfedfc80316bd7f`.
- 2026-08-30: Executed the event-region paid-H3 headroom contract once. It returned `STOP`: `0/6`
  cases passed, aggregate loss was `1.274681` versus `0.970323` (`-31.367%` gain), and compute,
  listening, route-failure and prediction-age guards failed. The retained result is 2,652,470 bytes
  with SHA-256 `f9fc189257358ceed498b2ad077d47f5c8ca3c867d2aa584fb804bf2e344ef96`.
- 2026-08-30: Three independent read-only audits reproduced the retained gates, verified strict
  finite JSON, complete denominators, arm/case pairing, config/commit identity and exact
  no-message replay, with zero mismatches. Added both terminal negative results to the unified
  experiment index; it now validates 193 rows, 158 contract IDs, 676 unique artifacts and
  250,313,322 referenced bytes.
- 2026-08-30: Updated the two runner tests that had intentionally assumed a retained output did not
  yet exist. They now use isolated output handling while preserving pending-authority and Git-state
  ordering checks. Final `make check` passed `268` tests, compileall and index validation; no
  experiment, learner, fresh-data or hardware action was triggered by verification.
- 2026-08-30: Decomposed the signed paid-H3 failure before choosing a successor. Relative to the
  whole-arm reference, the failed candidate used only `0.607/0.707/0.729x` sensing/compute/listen
  work but roughly `1.28--1.33x` origin, relay, planned, TX, RX and retry work. Repository-wide
  deduplication therefore selected one new transmission representation: a public-geometry integer
  spatial sketch with paid application-layer aggregation, rather than another threshold, lease,
  predictor, harmonic decoder or flat student.
- 2026-08-30: Froze the engineering design for
  `persistent_signed_step_end_spatial_sketch_train_v1`: ten new fit/tune/admission cases, three
  fixed integer sketch candidates, a physical rooted one-hop tree, exact additive/duplicate/
  saturation rules, cross-step store-and-forward ages, separate logical and physical accounting,
  and a tune stop before admission. Both execution authorities remain
  `pending_independent_review/false`.
- 2026-08-30: Closed two review defects before pausing. Step-end task bytes now require an exact
  successful-route, source reservation, realized origin-work, TX and RX join, while sink decoding
  requires the frozen rich tier's exact four logical compute units. The generic Python fold is
  explicitly engineering-only and cannot emit scientific/admission-eligible evidence. A
  disconnected admission topology was replaced with the unused `831001..831008` seed bundle, and
  all ten frozen cases now pass connected/H<=3/physical-edge preflight.
- 2026-08-30: Final verification passed `50` focused/shared transport tests and `make check` passed
  `297` tests with compile and unified-index validation; `git diff --check` was clean. Independent
  review returned `GO_FOR_PAUSE`, scoped only to the engineering design. No tune/admission runner,
  actual experiment, output artifact, index row, learner, fresh evaluation, Q7 or hardware action
  was created. Work is paused pending owner direction.
- 2026-08-30: Resumed the bounded direct-sufficiency implementation. Added three fixed
  public-geometry decoders, fully paid direct candidate/control rollouts, evaluator-issued scoring,
  exact `64x20` task denominators, requested/realized/transport/primitive ledgers, five-set
  fit-only static selection, the two-tune-case 15% stop and an O_EXCL retained runner. Admission,
  learner, fresh evaluation, Q7 and hardware paths remain absent from this runner.
- 2026-08-30: Closed two pre-execution access defects. The dry-run now constructs only public
  coordinates, radio graphs and rooted trees for all ten cases; admission task materialization is
  rejected before any task/fault/link/resource generator unless separate admission authority is
  present. Retained execution also rejects a GO config copied outside the canonical repository
  path, so authorization must belong to the clean committed tuple.
- 2026-08-30: One development test had briefly scored the old `823001..823008` tune bundle in
  memory, without printing a metric, selecting a design or writing an artifact. That bundle was
  removed from formal evidence and replaced before any retained run by the repository-unused
  `873001..873008` bundle. Final verification passed `53` spatial focused tests, `make check`
  passed `321`, and the full host suite passed `1794` with `2` skipped. Both formal outputs remain
  absent and both execution authorities remain pending/false.
- 2026-08-30: Independent preauthorization review found and closed one runner-provenance race.
  Actual execution now parses the contract from one immutable no-follow config snapshot, requires
  those bytes to equal the canonical blob at the launch commit, and compares both config bytes and
  repository state again before O_EXCL publication. The mutation poison fails before publication;
  independent runner/contract verification passed `20` tests and returned
  `GO_FOR_TUNE_AUTHORIZATION`. No scientific run occurred during this review.
- 2026-08-30: Committed the reviewed pending executable boundary, then changed only the tune
  authority pair to `go/true`; admission stayed `pending_independent_review/false`. Canonical tests
  now use the committed GO document, while rejection tests construct a paired pending/false copy.
  No task outcome or retained output was opened by the authority transition itself.
- 2026-08-30: Executed the bounded spatial-sketch fit-plus-two-case tune exactly once from clean
  commit `94adda05a85b5e201872aea526629fd5d24283ee`. It returned
  `STOP_NO_DIRECT_SPATIAL_HEADROOM`: the selected `rbf6_q10_ridge64` candidate had aggregate MSE
  `0.135245350875` versus `0.008980136686` for the strongest whole-arm controls, a `1406.05%`
  regression, and passed `0/2` cases. The retained 245,160-byte result SHA-256 is
  `9a4828e22841e2c6d61b3ee93ccf0ff7cf23bab9385f833b045dcb6cd3902af4`.
- 2026-08-30: Recomputed the strict JSON/provenance, exact `5x2` fit and `3x2 + 4x2` tune rosters,
  `64x20` task denominators, paired environment/spec/tree hashes, selected static reporter set
  `(5,6,7,8)`, selected candidate and terminal gate without mismatch. Added the closed result to
  the unified index, now 194 rows, 159 contract IDs, 677 unique artifacts and 250,558,482 referenced
  bytes. Aggregation admission, learner, fresh evaluation, Q7 and hardware remained unopened; work
  is paused for internal review.
- 2026-08-31: Resumed from the three terminal signed/event/spatial negatives and selected one
  non-duplicate decoder-only hypothesis. A development-only eight-task probe showed that a
  sequential public-geometry Gaussian innovation update reduced macro MSE from `0.00478051` to
  `0.00308394` on all `8/8` task tapes; those seeds are recorded as consumed design probes and are
  disjoint from every formal roster. This is hypothesis selection only, not network or system
  evidence.
- 2026-08-31: Implemented the frozen causal kernel-filter package. The formal candidate reuses the
  exact legal-local scalar trace, produces sample-hold and three Q12 kernel rows from one official
  evaluator release, locks full `64x20` denominators, and compares against the strongest whole-arm
  controls with requested/realized/transport/latency/availability/padded-integer non-inferiority.
  All ten public topologies pass connected H<=3 dry readiness without task materialization;
  pending admission fails before task generation.
- 2026-08-31: Verification passed 33 focused tests, `make check` passed 355 tests, and the full host
  suite passed 1828 with 2 skipped; compile and `git diff --check` passed. All new handwritten files
  remain below 600 lines. Tune/admission stay pending/false, and no formal output, learner, fresh
  data, Q7 or hardware path was opened.
- 2026-08-31: Committed the pending executable tuple as `a68903c`, then verified a clean worktree,
  exact config blob equality, absent/ignored retained outputs, an unused experiment ID, and no
  earlier history/index/output occurrence of either tune seed bundle. The runner exposes no
  admission mode. Final pre-run review therefore changed only the tune authority pair to
  `go/true`; admission, learner, fresh evaluation, Q7 and hardware remain closed.
- 2026-08-31: Executed the authorized causal kernel-filter tune exactly once from clean commit
  `77f61bfda4098a66ed606b6b1f459472dcf7012d`. It selected
  `gaussian_sigma12m_q12` and returned `STOP_NO_CAUSAL_KERNEL_FILTER_HEADROOM`. Same-trace task
  gains versus sample-hold were `42.376%` and `23.029%` (`36.961%` aggregate); gains versus the
  strongest whole-arm task references were `29.910%` and `23.029%` (`27.701%` aggregate).
  Only `1/2` cases passed because the first case failed whole-arm work non-inferiority and
  aggregate sensing, compute, listening, idle-listen and prediction-age guards failed.
- 2026-08-31: Independently re-parsed the strict finite JSON and reproduced the fit selection,
  full `64x20` denominators, same-trace action/work/latency/availability joins and terminal gate
  without mismatch. Added the 261,534-byte result (SHA-256
  `1c53b23beaa63b075b84b40792b84f7f18697b71c69dd78370e0927a4adfe114`) to the unified index,
  now 195 rows, 160 contract IDs, 678 unique artifacts and 250,820,016 referenced bytes. The
  exact recipe is closed; admission, learner, fresh evaluation, Q7 and hardware remain unopened.
  Work is paused for owner review.
- 2026-08-31: Decomposed the terminal kernel result into decoder benefit versus acquisition cost.
  The successor fixes `gaussian_sigma12m_q12` without another parameter choice and moves it to the
  pre-existing low-work periodic scalar trace. It freezes two new fit and six new train-only screen
  cases, four complete controls and a `5/6` plus aggregate task/resource Pareto gate. The experiment
  ID and all 64 seeds are absent from prior Git history and the unified index; the retained output
  is absent and ignored.
- 2026-08-31: Completed the pending periodic-kernel software boundary without materializing formal
  task outcomes. All eight public radio graphs are connected with rooted depth at most three; the
  dry-run reports no task/fault/link/resource/transport materialization and no learner/fresh/Q7/
  hardware authorization. Focused verification passed `60` tests, `make check` passed `382`, and
  the full host suite passed `1855` with `2` skipped. The only full-suite repair was syncing one
  stale experiment-index test from `194/159/677` to the already validated `195/160/678` counts.
- 2026-08-31: Committed the pending executable boundary as `0ffc5ee`, then repeated clean-commit
  preflight: config bytes matched the commit blob, source-result SHA matched, the output and index ID
  remained absent, and topology-only dry readiness stayed write-free. Changed only the paired
  screen authority to `go/true` at the scientific-design level; admission, learner, fresh, Q7 and
  hardware remain false.
- 2026-08-31: Committed the paired screen authority as `f4c1e19` and executed the fixed train-only
  screen exactly once. It returned `STOP_NO_PERIODIC_KERNEL_PARETO_HEADROOM`: the candidate improved
  aggregate MSE by `34.541%` versus same-trace sample-hold and `25.836%` versus the strongest complete
  references, passed every aggregate sensing/listening/age repair and was Pareto-nondominated, but
  only `4/6` cases cleared the frozen `15%` task threshold instead of the required `5/6`.
- 2026-08-31: Independently verified strict finite JSON, mode `0600`, clean-commit/config/source
  provenance, exact `5x2` static fit and `4x6` control rosters, six one-release same-trace joins,
  full denominators, Pareto axes, aggregate repair and the terminal decision with zero mismatch.
  Added the 496,353-byte result (SHA-256
  `5c421a4b4367420f269b6ddbecb09582166b23e39014286ac8be9d98f3e4d49f`) to the unified index,
  now 196 rows, 161 contract IDs, 679 unique artifacts and 251,316,369 referenced bytes. Admission,
  learner, fresh, Q7 and hardware remained unopened; final `make check` passed `382` tests.
- 2026-08-31: Decomposed the two unstable periodic-kernel cases before defining a successor. The
  retained kernel remained useful, while reporter coverage varied across public geometries. A
  repository-wide exact search found no existing A-optimal/covariance-based public-geometry
  acquisition implementation, so the next falsifier changes reporter selection rather than
  retuning cadence, thresholds or the decoder.
- 2026-08-31: Implemented the pending
  `persistent_signed_public_a_optimal_kernel_train_v1` package. A frozen fixed-point covariance
  update chooses four reporters in each of eight epochs using only public positions; no task,
  fault, resource or transport outcomes enter the table. Nonreporting, non-relay nodes do not run
  scout probes, and no assignment/control packets are sent.
- 2026-08-31: Expanded the complete reference envelope to matched-direct, fit-selected static,
  periodic and legal-local acquisition, each decoded by both sample-hold and the same fixed kernel.
  The sample-hold and kernel static variants each select from the same five predeclared reporter
  sets using only the two fit cases. The candidate also emits an exact same-trace sample-hold row.
  The strict gate retains full
  `64x20` denominators, `15%` case/aggregate gain, `5/6` case stability, whole-arm work/latency/
  availability/padded-compute non-inferiority and Pareto non-domination.
- 2026-08-31: Froze two new fit-only and six new screen seed bundles. Topology-only readiness found
  all eight public radio graphs connected, rooted depth at most two, and schedule hashes
  deterministic; no scientific tape was materialized. The canonical normalized config SHA-256 is
  `17cdf371f44b7cb08adadce6a5df665d239a83691e7a89caf618d23b437fe320` and authority remains
  `pending/false`.
- 2026-08-31: Pre-execution static review found two pending-only defects before any outcome was
  opened. The generic kernel bundle still rejected static traces despite the new decoder path, and
  the public covariance forecast carried four temporary greedy-selection updates into the next
  epoch in addition to all eight planned observations. Static kernel bundles are now accepted and
  tested; greedy selection uses a scratch covariance while the eight-step forecast starts from the
  true epoch prior.
- 2026-08-31: Verification passed `91` new/related focused tests, `make check` passed `413`, and the
  full host suite passed `1886` with `2` skipped. Compile, strict dry-run and `git diff --check`
  passed; all handwritten files remain below 600 lines. The dry-run reports no task/fault/link/
  resource/transport materialization, and the retained output is absent. No scientific run,
  learner, fresh evaluation, Q7 or hardware action occurred.
- 2026-08-31: Restored the user-required `scripts/check_terminal_namespace.py` command without
  restoring the retired versioned terminal-registry chain. The compatibility preflight validates
  the single unified experiment index, rejects any matching terminal ID or config path, accepts
  both `contract_id` and `experiment_id` documents, and fails closed on identity/path/JSON errors.
  Three focused tests passed, the exact A-optimal preflight returned `namespace_open`, and the
  compact repository gate passed `416` tests.
- 2026-08-31: Committed the reviewed A-optimal screen authority and invoked the frozen train-only
  runner once. It stopped before O_EXCL publication while decoding the first newly enabled static
  kernel control: the state update could emit `-128`, but the scientific prediction roster
  correctly accepts only the task's symmetric signed-Q7 range `[-127,127]`. The retained output is
  absent and no task metric, selected fit row or gate decision was printed or used. This is an
  infrastructure failure, not a scientific result; the contract was immediately relocked to
  `pending/false` before the outcome-independent repair.
- 2026-08-31: Unified the fixed kernel's sequential state saturation with the task and scientific
  registry at symmetric Q7 `[-127,127]`. A synthetic two-observation overshoot regression and a
  complete 64-step static-kernel decode on an already consumed development case now pass. Related
  focused verification passed `54` tests, `make check` passed `418`, and the full host suite passed
  `1891` with `2` skipped; compile, dry-run, index validation and `git diff --check` also passed.
  The canonical A-optimal contract remains `pending/false`, its output remains absent, and no
  learner, fresh evaluation, Q7 deployment or hardware path was opened.
- 2026-08-31: Independently reviewed the clean repair commit, reauthorized only the paired
  screen-authority state, repeated the mandatory namespace/config/source/output preflight, and ran
  the unchanged train-only screen. It returned
  `STOP_NO_PUBLIC_A_OPTIMAL_ACQUISITION_HEADROOM`: candidate MSE was `0.0258436` versus
  `0.00753871` for the strongest whole-arm references, a `242.812%` regression, and `0/6` cases
  passed. The candidate still improved its exact same trace over sample-hold by `45.174%`, but
  latency failure rate and p99 prediction age also failed.
- 2026-08-31: Independently re-parsed the strict finite mode-0600 result and exactly reconstructed
  clean-commit/config/source provenance, all 80 task rows, `5x2` static fit, `8x6` complete control
  roster, six candidate same-trace joins, full denominators, selected static set `(1,17,18,19)`,
  work/Pareto axes and the terminal gate. Added the 856,201-byte result (SHA-256
  `0f70fcf95a45ccfd341e1e6f72c4fed09d2e9b46d089d4368d1d0e5928732857`) to the unified index,
  now 197 rows, 162 contract IDs, 680 unique artifacts and 252,172,570 referenced bytes. Paid
  dynamic assignment, learner, fresh evaluation, Q7 and hardware remain unopened. The retained
  output-aware runner test and final compact gate passed `11` and `418` tests respectively;
  compile, index validation and `git diff --check` passed. Work pauses.
