# Test suites

Tests stay in one directory to avoid import and fixture churn, but commands are layered by scope.

| Layer | Command | What it checks | Default cleanup verification |
|---|---|---|---|
| Unit | `make test-unit` | Pure math, data structures, codecs, masks, model shapes, and integer parity | Yes |
| Integration | `make test-integration` | Simulator, physical world, causal episode, replay, and routed transport joins | Bounded subset only |
| Hardware-host | `make test-hardware` | Host-side build, board inventory, firmware, OTA, and PPK2 contracts | No |
| Confirmatory | `make test-confirmatory` | Evidence-index integrity and repository hygiene | Yes |
| Long-run | `make test-long` | Explicitly listed training and optimization regressions | No |

`make check` runs compile, metadata-index, unit, integration, and confirmatory layers. It does not
run the hardware-host or training-heavy long-run layer.

P1 semantic contracts and bounded synthetic analysis are unit tests in
`test_p1_semantic_contracts.py` and `test_p1_analysis.py`. Source-bound P1 adapters are integration
tests in `test_p1_data_adapters.py`; they skip when optional public data is absent. The P1 CLI test
uses only its non-writing dry-run path.

The Indoor Spatial Patterns source unit test freezes the public campaign identities and the
Sample00-fit/Sample01-validation versus unopened Sample02--05 LAB2 boundary. It uses only injected
bytes and offline plan paths: it never downloads real data, opens the held deployment, or establishes
a fresh, radio, energy, multihop, deployment, learner, role, or confirmatory claim.

The UK-AIR London PM2.5 source tests freeze five method-consistent stations, 2021--2023 ratified
development files, the GMT hour-ending clock, and an unopened 2024 year. The unit layer uses
injected bytes and an offline plan; the integration layer parses local development files when
installed. Neither layer requests 2024 or establishes radio, energy, deployment, role, hardware,
firmware, UI, or fresh-confirmation evidence.

The UK-AIR context unit tests freeze missing-aware fit semantics, next-cut local persistence,
pre-current one-node schedules, future-prefix isolation, and shared-action full/diagonal decoding
on synthetic fields. They neither open source files nor establish a development result, radio or
energy claim, deployment transfer, role necessity, fresh confirmation, firmware, hardware, or UI.
The adjacent experiment tests freeze the 2021-fit/2022-select/2023-replicate matrix, exact canonical
configuration, paired-day comparison seam, and offline non-writing runner using fixtures only.
The UK-AIR event-value tests freeze fit-derived integer sensing budgets, pre-current periodic and
covariance schedules, MSE/MAE block pairing, trimmed sensitivity and an external 24-hour PM2.5
regime split on synthetic fields. They do not open 2024 or establish a system or health claim.
The adjacent experiment tests pin the failed parent result, the development-only matrix and its
uniform regime/health gate, while keeping the CLI dry path source- and write-free.

The EPA AQS PM2.5 source unit test freezes two official metadata identities, one same-method
36-monitor roster across three development metros and one outcome-unopened metro, and a generic
download prohibition. The integration test only verifies locally installed Site/Monitor metadata;
it fails if an hourly outcome archive is present and never establishes task, method-history, radio,
energy, deployment-transfer, role, hardware, or fresh-confirmation evidence.

The EPA AQS development unit test corrects that metadata-only hypothesis: it joins official 736
retro-corrected T640 rows with subsequent 636 rows at the same site, excludes the old 236 values and
two unsuitable metadata candidates, and proves held-2024 isolation with fixture archives. Its
integration companion streams the three pinned 2021--2023 national archives only after a selected
site prefix match and verifies the 8/11/7-node development counts. This is source readiness, not a
task result, fresh confirmation, packet/energy measurement, or role claim.

The EPA AQS opportunity unit test binds one-hour-ahead K=2 action traces to their deployment-specific
fit field, replays every selector under the same full/diagonal decoder pair, and separates minimum
sensing from padded all-node sensing. Synthetic fixtures exercise causal-cut, future-oracle,
matrix-count, config and non-writing CLI behavior. The real bounded run is a development task
diagnostic only; it does not open 2024 or establish radio, energy, role, learner or hardware evidence.

The EPA AQS qualifier-sensitivity unit test keeps the retained models, actions, targets and full
decoder fixed while stratifying target-cell error by official EPA QA, informational and requested-
exclusion codes. Qualifiers are evaluator-only: they cannot alter fitting, availability, selection or
decoding. The bounded development diagnostic neither invalidates qualified standard values nor opens
2024, and it establishes no radio, energy, role, learner, hardware or system claim.

The EPA AQS two-stage unit test crosses periodic, oldest and posterior-covariance pre-current
four-node activation with local or receiver-conditional fast K2 reporting. It verifies that inactive
current values are never read, every candidate uses exactly four sensing and two reporting operations,
and the full decoder reproduces the parent action semantics when all four fixture nodes are active.
The real bounded matrix is an ideal-arbitration task ceiling: it does not establish paid coordination,
slow-role necessity, radio, energy, learner, hardware, system or held-2024 evidence.

The EPA AQS native-recovery unit test isolates complete/partial/complete hourly transitions, prevents
unavailable nodes from sensing or reporting, and compares underfilled controls, exact-report
value-blind fallbacks, local-current contention and privileged ceilings under one full decoder.
Synthetic fixtures check current/future information cuts, report parity, paired environments and a
source-free dry CLI. The development matrix uses only native transient missingness; it is not evidence
for long faults, a paid MAC, radio/energy behavior, roles, learning, hardware, or held-2024 performance.

The EPA AQS event-profile unit test keeps the WHO 24-hour exposure threshold, fit-year AR residual
change threshold and official event qualifier as three distinct semantics. It freezes fit-selected
two-node sentinel scoring, onset-risk denominators, persistence/calendar controls, false-alarm and
detection-delay metrics, and a source-free dry CLI. The real profile is development-only task
selection: qualifiers remain evaluator-only and it establishes no policy, radio, energy, role,
learner, hardware, system, health-effect or held-2024 evidence.

The EPA AQS sentinel-factorial unit test crosses three pre-current reporter controls, fit-season and
fit-month slow roles, and one ideal same-cut local-score top-two ceiling with three shared detectors.
It locks all-node sensing, exact two-report parity, per-arm local-score compute, paired monthly onset
metrics, action replay and a source-free dry CLI. The development matrix is a reporting/coordination
root-cause test: ideal transport and unpaid arbitration make every arm admission-ineligible, and it
establishes no sensing saving, radio, energy, role necessity, learner, hardware or held-2024 claim.

The EPA AQS threshold-priority access unit test freezes one public unique-node window and two
one-shot randomized contention mechanisms in one shared matrix. It locks node-local threshold and
public-key information cuts, collisions, event underfill, early close, per-node listen/frame work,
future-prefix invariance, deterministic replay, two-way seed/month intervals and a source-free dry
CLI. This remains an abstract single-collision-domain task/access diagnostic: minislots have no
physical duration or energy meaning, and it establishes no EPA radio, nRF52840, role, learner,
hardware, system or held-2024 claim.

The UWA underground-farm source unit test freezes three official cleaned-CSV identities and a
development-only boundary. It uses injected bytes to verify atomic selective acquisition and an
offline, non-writing default CLI; it does not parse source values or establish a task, packet,
topology, energy, deployment, role, hardware, or confirmatory claim.

The UWA underground-farm parser tests freeze exact cleaned-CSV schemas, packet-reset segmentation,
cross-receiver public packet identity, payload equality and source-free readiness CLI behavior on
fixtures. They do not treat packet-ID gaps as radio loss or establish a stable 24-sensor roster,
absolute PRR, energy, multihop, deployment, role, hardware, or confirmatory claim.

The UWA receiver-diversity tests freeze an integer packet-ID scheduled-update proxy, a pre-outcome
receiver-action cut, fit/static and paid dual-probe policies, full versus union-observed clocks,
matched information-masked accounting and a source-free runner. Missing IDs remain ambiguous
application updates rather than proven radio loss; the experiment is development-only and cannot
establish native listen energy, deployment, role, firmware or hardware evidence.

The Indoor Spatial Patterns loader integration test uses synthetic MAT-v5 and XLSX fixtures to lock
the observed 13-column schema, MATLAB column-major order, exact timestamp workbook layout, published
coordinates, and fail-closed schema drift. It does not open local source files or any held outcomes.

The Indoor Spatial Patterns reporting unit tests freeze a parallel causal matrix of periodic and
static controls, send-on-delta and model-innovation triggers, diagonal/full/censored decoders, exact
report work, prefix causality, and common-cell metrics using synthetic fields only.

The Indoor Spatial Patterns budgeted unit tests freeze synchronized integer report credit, public
opportunity replay, bounded burst capacity, and the distinction between budget-blocked absence and
legally informative no-send. They use synthetic fields only.

The Indoor Spatial Patterns active-role unit tests freeze the pre-sample hourly role cut, Q7 prior
sync, fit-only static gain, current-local priority rule, inactive-node access boundary, matched role
and reporting factors, and explicit ideal-contention work. They are synthetic mechanism tests, not
radio, latency, energy, held-deployment, firmware, hardware, or role-necessity evidence.

The Indoor priority-access tests freeze fit-only logarithmic priority quantization, 2/4/8-bit bucket
semantics, unique node-id minislots, deterministic ordering, saturation, grants and aggregate waiting
work. The timer remains an unmeasured single-collision-domain abstraction rather than BLE evidence.

The Indoor low-overhead access tests compare single-close timer4, fit-only two-tier reserved access,
keyed fixed-window threshold contention, and 4-bit bucketed hash windows. They account for abstract
wait/listen slots, decoded data and control byte endpoints, collision and underfill without converting
them to radio time or energy.

The Indoor current-VoI tests freeze an outcome-independent active roster, current/lagged/shuffled
local priority cuts, exact combinatorial covariance and fit-only causal age-risk schedules, and shared
full/diagonal decoder evaluation with pre-update fixed denominators. They use synthetic unit fixtures
and do not open any source campaign.

The Indoor information-access tests combine fit-only static priority formulas with current or lagged
local cuts and explicit ideal, grant, close, tier, window and bucketed access traces. They verify
causal locality, variable-delivery denominators and separated abstract slot/frame work on fixtures.
The paired development tests freeze the three consumed-LAB1 cells, derive the smallest qualifying
hash width from both declared phases, and keep dry execution source- and write-free.

The Indoor context-transfer tests freeze the station-ID-free local-state features inherited from
the Beijing diagnostic, next-cut one-step persistence, Sample00-only fitting, Sample01 consumed
replication, matched two-node pre-current schedules, and a source-free runner. They are a LAB1
root-cause test only: failure cannot be tuned on Sample01 or used to open LAB2, and success would
still establish no transport, energy, role, collaboration, firmware, hardware, deployment, or UI
claim.

The Intel material-error-age unit tests define a fit-only continuous-temperature tolerance, reset
consecutive error age at missing target gaps, keep the global availability-age arm diagnostic-only,
and pair task and work rows across already-consumed transport seeds. They do not open a new source,
new outcome seed, native radio trace, learner, role, energy, firmware, hardware, deployment or UI.

The Intel joint-receiver-posterior unit tests freeze deterministic assumed-density and bounded-
mixture approximations of a full Kalman receiver state. They verify next-cut application-receipt
conditioning, exact receipt-absence Bayes probabilities, component caps, joint moments and full-
covariance marginal values on synthetic arrays only; they are not an exact filter or experiment.

The Intel structured paid-receipt tests place the one- and eight-component joint posteriors inside
the causal forward/reverse transport loop. They lock H12 count/work envelopes, next-cut receipt
visibility, future-prefix invariance, exact full-decoder replay and combined per-node accounting on
synthetic fixtures. Global same-cut coordination and dense receipts remain privileged diagnostics.

The Intel structured receiver-posterior experiment tests freeze the consumed-design comparison of
one- versus eight-component posterior approximations, paid-visible versus paid-ignored receipts,
and the exact/no-feedback receiver-state teachers. They validate only config, roster, decision and
non-writing CLI boundaries; they never open consumed-audit data, LAB2, hardware or a learner.

The Intel receiver-polling unit tests freeze a schedule-before-sense cut, separate requested sensing
from observed reports, and replay receiver covariance/age schedules through keyed directed transport
and the full decoder. Dynamic grants remain unpriced and admission-ineligible; the tests use only
synthetic arrays and do not open consumed-audit data, LAB2, hardware, or a learner.

The Intel receiver-polling experiment tests freeze the consumed-design 8-seed architecture matrix,
the matched-sensing and incumbent task comparisons, and a source-free dry runner. A passing result
may only activate a fully charged downstream-grant pilot; it is not role, radio, energy, deployment,
fresh-evaluation, firmware, hardware, or UI evidence.

The Intel freshness-health factorial unit tests cross no/H4/H8/H12 local freshness caps with and
without the frozen path price in one consumed-data matrix. A common voltage-health mask is applied
only by the evaluator to the same actions, transport outcomes, and predictions; selection remains
on the raw temperature target and never opens new outcome seeds, held data, hardware, or a learner.

The Intel hybrid push-pull unit tests keep the current-local event trigger as a fast path and choose
at most one receiver-state corrective pull before current remote values or availability. They lock
sender-cache updates on attempted reports, exact prior-delivery causality, a fit-q90 material-risk
proxy, and stepwise/batch keyed-transport and full-decoder equality. The downstream grant is not yet
transported or charged, so these rows are privileged design ceilings rather than system evidence.

The Intel material-risk safety tests fit magnitude, age-weighted, and static-path-work-normalized
local overrides using only the trigger-fit interval and periodic report/path-work budgets. They lock
own-node causal inputs, whole-arm task/work selection, frozen audit replay, and a source-free default
runner; the matrix reuses consumed intervals and outcome seeds and makes no fresh or hardware claim.

The priority-access development tests freeze the parallel 2/4/8-bit consumed-LAB1 matrix, a
Sample00-only fidelity/work selection, matched scheduled and role controls, explicit extra-work axes,
and a non-writing runner. They cannot convert minislots to energy/latency or open the LAB2 deployment.

The active-role development tests freeze the six whole-arm LAB1 matrix, Sample00-only model fit and
consumed LAB1 mechanism screen, exact report/sensing parity, separate minimum
and padded work views, and a non-writing runner. A positive result only promotes explicit MAC/link
closure; it cannot open LAB2 or establish deployment, energy, firmware, hardware, or UI evidence.

The Indoor Spatial Patterns development-matrix unit tests lock Sample00-only chronological fitting,
whole-arm selection before Sample01 validation, transfer-safe references, two horizons, full
denominators, root-cause controls, and a source- and write-free dry runner. Scientific execution is
explicit and may not open the four-campaign LAB2 held deployment.

The Beijing opportunity unit tests lock range-bounded archive decoding, the unopened final-year
boundary, train-fitted state-space updates, exact-K selector cuts, local-prefix causality, matched
selector/decoder replay, legacy-result reproduction, and a non-writing CLI. The retained audit may
use only the already-consumed March 2015--February 2016 interval. All nodes sense; local bid ranking
is free coordination, so these tests establish information opportunity rather than network, radio,
energy, deployment, learner, role, or final-year evidence.

The Beijing loss-semantics unit tests freeze sender actions before semantic-keyed iid frame draws,
separate sender attempt-cache from sink receive-cache, and compare naive silence, received-only and
privileged loss-label decoding on an identical transport tape. They reproduce the reliable parent
exactly and account retries, link ACKs, listeners and failed frames, but are aggregate-loss
sensitivity rather than native Beijing radio evidence.

The Beijing loss-sensitivity experiment tests freeze the p=0.9, zero/one-retry, eight-seed
mechanism-select matrix and a source-free default runner. They keep the consumed audit and reserved
year closed; any retained result is a direct-link aggregate-IID root-cause pilot, not native radio or
fresh deployment evidence.

The Beijing loss-replication tests freeze the selected one-retry mechanism on the already-consumed
2015 audit with no reselection, and keep the 2016--2017 reserve closed. The default CLI remains
source- and write-free; passing can support only aggregate-loss replication, not native radio.

The Beijing fresh-loss tests freeze a one-shot March-2016--March-2017 evaluation before any source
read and keep its default CLI source-free. The candidate, controls, seeds, loss condition, metrics
and gates are inherited without tuning; even a pass remains aggregate-loss rather than radio proof.

The Beijing active-access tests freeze pre-current all/rotating/covariance active rosters, fit-only
report-budget calibration, exact active-value isolation, semantic-keyed frame-slotted collisions,
one retry, slow-role bitmap work, full-decoder silence semantics, and endpoint peak accounting on
synthetic traces. They are aggregate-IID development mechanics, not native radio, energy, held-year,
role-necessity, firmware, hardware, or deployment evidence.

The Beijing hybrid-sampling tests freeze a periodic sensing floor, strictly next-cut local burst
state, a fit-only residual `G_sense`, and ineligible sentinel wake ceilings. They ensure an inactive
current value cannot change the current or next action and distinguish local state (no message) from
unpaid spatial wake control. Fixtures are synthetic; no fresh year, peer-radio, energy, deployment,
role-necessity, learner, firmware, or hardware claim follows.

The Beijing hybrid-sampling experiment tests freeze the 64-row mechanism-select matrix, 40-row
consumed-audit replication, fit-only threshold and statistical-neighborhood construction, complete
task/sensing/communication gate, and source-free default runner. Only the message-free local-burst
arms are eligible; sentinel wake and same-cut arms remain diagnostic ceilings.

The Beijing hybrid-attribution unit tests separate a fixed periodic sensing floor from local
self-burst state, and event censoring from report-all transport. They require received-only,
naive-silence and loss-label decoders to share an exact action and transport tape; the loss-label
cell is diagnostic only. Synthetic fixtures do not reopen either Beijing evaluation range.

The Beijing persistence-hazard unit tests fit a one-step self-trigger from fit-only local event
severity, with or without bounded prior run length. They lock the next-cut information boundary,
the fixed probability cutoff, periodic sensing floor, and decoder-paired transport on synthetic
fixtures. They neither tune on consumed selection/audit ranges nor open the reserved final year.

The persistence-hazard experiment tests freeze the two-seed mechanism-select pilot, its 80% task-
gain retention and 15% sensing-reduction rule, exact communication guards, and a source-free default
runner. Failure closes cutoff tuning without opening the consumed audit or reserved final year.

The Beijing task-value-trigger tests compare a stronger causal local context model with a report
classifier weighted by fit-only full-decoder marginal reconstruction value. A 28-day fit-block rule
calibrates one wake cutoff under a sensing cap; strict next-cut locality and decoder-paired transport
are locked on synthetic fixtures. They do not open consumed audit or fresh-year outcomes.

The task-value-trigger experiment tests freeze both causal models beside fixed/no-burst controls and
an ineligible useful-wake oracle over two consumed design seeds. The default runner is source-free;
passing can only expand paired seeds/audit and cannot establish radio, role or deployment evidence.

The frozen hybrid-attribution experiment tests bind eight factor cells over eight paired seeds in
both mechanism-select and the already-consumed audit, require exact decoder/action/transport pairing,
and gate persistence separately under received-only and naive-silence decoding. Its default CLI is
source- and write-free; it never opens the frozen fresh year.

BattLeDIM parser tests lock nominal hydraulic-topology parsing, leak-curve onset derivation, and
the sensor-level graph projection without opening source files. Its integration checks verify the
hash-bound, timestamp-aligned 2018 pressure/leakage and demand/flow/tank-level files while leaving
2019 outcomes unopened. The auxiliary SCADA tables are centralized diagnostic process context,
not homogeneous pressure nodes or free radio telemetry. The nominal EPANET graph is a sensing
prior, never measured radio or deployment evidence.

The BattLeDIM reporting-opportunity tests lock a causal per-node seasonal innovation, fit-prefix
threshold/alpha selection, exact train-event and topology-only static K=4 controls, a one-week
placebo, full report-burst accounting, and a non-writing CLI. The explicit 2018 pilot adapts only
reporting: all 33 pressure nodes still sense every step, and report counts are not measured bytes,
radio, energy, or deployment evidence.

The BattLeDIM ordered-graph tests lock fit-prefix priority bins, public rotating timer micro-slots,
an exact four-report cap, a free-common-offset/nonnegative-amplitude hydraulic graph decoder,
decoder-matched exhaustive static K=4 selection, full six-leak gates, and a non-writing CLI. The
explicit 2018 pilot is truth-window-conditioned development evidence: analytic timer slots and
payload counts are not measured contention, latency, bytes, radio, energy, deployment, learner, or
role evidence, and it does not open 2019.

The BattLeDIM matched-detection tests lock causal per-node rolling empirical tail scores, a fit-only
three-history choice, per-arm 5% false-alarm calibration, exhaustive detection-fitted static K=4
selection, deterministic round-robin coverage, exact four-report accounting, full six-event gates,
and a non-writing CLI. The explicit audit gives the candidate an ideal collision-free continuous
timer and therefore is an optimistic mechanism ceiling; it is not an online multi-alarm system or
a conformal-coverage, measured-latency, radio, energy, learner, deployment, or role result.

The BattLeDIM task-semantics tests lock the retained matched-detection result as a parent, preserve
all five old arms, distinguish first-positive leak onset from ten-percent onset, count overlapping
leaks and long-ramp early alarms, quantify weekly common-mode/clean-row PCA structure, and mark the
per-event exhaustive K4 selector as an illegal diagnostic. Its run uses consumed 2018 development
data only; it does not turn a naive start-window re-score into an online multi-alarm result, select
a new model, or open the 2019 evaluation data.

The BattLeDIM continuous-evaluation tests define one chronological incremental-leak stream with
disjoint one-week response windows anchored at each first-positive leak step. They distinguish
false alarms outside onset windows from redundant alarms after a detection, retain a full event
denominator with horizon-plus-one censoring, localize the actual reporting sensor in hydraulic
hops, and lock a causal persistence/rearm alarm emitter. This is an AutoRole task metric informed
by the official start-time scoring semantics, not a reproduction of the competition economic score.

The BattLeDIM continuous false-alarm tests lock the retained selector-by-statistic matrix and its
fit-selected Hotelling operating points before attributing nuisance alarms. They compare score
exposure under static, current-dynamic, and one-step-lagged selections; align alarms with selector
changes, chronological drift, active-leak count, and reporting-sensor concentration; and preserve
the consumed-2018/no-2019/nonpromotion boundary. The lagged selector is diagnostic only until a
new paired mechanism matrix is predeclared.

The BattLeDIM persistent-selector/detector tests cross seven exact-K selectors with three causal
detector traces under the same chronological evaluator. They lock prior-step responsibility
updates, 6/12/72-step minimum dwell, independent partition resets, fit-only whole-cell selection,
all 504 grid rows, explicit switch/assignment work, and a non-writing CLI. The consumed-2018
matrix can establish a task-mechanism signal only; all-node sensing and analytic global ordering
remain outside deployment, radio, energy, learner, firmware, hardware, and role evidence.

The BattLeDIM multimodal data-sufficiency tests cross six official process-data views, five causal
change lags, and three temporal detectors under one three-part fit/tune/consumed-validation
evaluator. They lock feature counts, future-poison invariance, fit-only operating points,
tune-only whole-cell selection, all 2,160 grid rows, and a non-writing CLI. Flow, demand, and tank
level are centralized diagnostic context; this matrix does not make a distributed telemetry,
deployment, radio, energy, learner, firmware, hardware, or role claim, and 2019 remains unopened.

The BattLeDIM reporter-dropout tests exhaust the four reporters in the parent fit-selected static
K=4 set and compare fixed, hydraulic, correlation, split-stable, round-robin, current-information,
and post-outcome spare choices under one Hotelling detector/evaluator. They lock fit-only legal
selection, exact-K failure exclusion, the full 4-fault by 6-event denominator, whole-arm nuisance,
miss and localization guards, and a non-writing CLI. This consumed-2018 matrix tests obvious
permanent-dropout task opportunity only; K4 replacement costs one more report than degraded K3,
and current/validation diagnostics are not paid or deployable controls.

The BattLeDIM joint-fault signal tests compare seven mechanisms on identical train-scaled bias,
drift, and stuck tapes. They lock clean-prefix-only residual fitting, deterministic pre-current
four-report probes, a strict one-step neighbor cut, full interval and node-step denominators,
fit-only threshold selection, leak-onset confusion counts, explicit report/message work, and a
non-writing CLI. Current all-node residuals and exact labels are diagnostic ceilings; controlled
sensor faults are not native BattLeDIM observations, and the hydraulic graph is not a radio graph.

The BattLeDIM common-mode fault tests freeze the consumed-2018 versus held-2019 boundary, fit a
per-target common hydraulic residual using only 2018 source values, and compare fixed, EWMA,
confirmation, age-belief, all-node, and exact-label mechanisms on paired bias/drift/stuck tapes.
They lock the same paid K=4 report group, prior-observation scheduling, full fault/leak denominators,
fit-only thresholds, whole-task gates, and a non-writing CLI. The controlled sensor faults are not
native labels; the nominal hydraulic graph is not a radio graph, and no role or deployment claim
follows automatically from a held-year signal result.

The BattLeDIM online-calibration tests compare frozen, invariant, global-window, and per-node-window
threshold mechanisms on the already-consumed 2019 year. They lock strictly-prior paid-score updates,
commissioning silence, unrelated-node isolation, identical K4 work, privileged boundaries, and a
non-writing CLI. This matrix is exploratory root-cause evidence, not a fresh confirmation.

The BattLeDIM robust-quantile tests lock a matched parallel mechanism matrix for the identified
adaptation-versus-contamination failure. They cover pooled causal commissioning, magnitude-independent
stochastic quantiles, hard-rejection and winsorized controls, development-only family selection,
explicit label-excluded/clean-twin privilege, casewise gates, and a non-writing CLI. The diagnostic
year remains consumed, so even a passing mechanism requires an independent source or unopened domain.

The Exathlon tests lock six source-pinned four-node process-failure traces, causal handling of source
timestamp gaps and `-1` telemetry sentinels, a label-informed exploratory boundary, and one paired
eight-mechanism calibration matrix. Privileged rows diagnose task signal and contamination only;
the source provides neither spatial/radio topology nor fresh sensor-fault or role evidence.

The Room Climate source tests lock a commit-pinned, location-selective acquisition boundary. They
allow locations A/B and their floor plans for development while proving that location C is not
selected or written. Blob bytes are checked against Git object identity before atomic publication;
the strict adapter additionally preserves each irregular native sensor-arrival row and rejects a
fabricated simultaneous-node matrix. Readiness may consume A/B only; neither test authorizes C.

The Room Climate reporting tests run five mechanism families in one synthetic paired matrix. They
lock native-row causal decisions, per-node report quotas, file resets, fit/select/validation/transfer
separation, decoder fitting and the illegal-oracle boundary; the real runner remains non-writing by
default and never opens location C.

The Room Climate timing/content tests keep the selected Page report trace fixed while separately
exposing received-packet timing, delivered payload state, and both together. They prove that a
suppressed native opportunity cannot leak its node or value to the sink, retain exact report work in
payload ablations, and compare Page, periodic, local-logit innovation, and local-logit confidence
mechanisms on one full-denominator A/B roster. Location C remains unopened.

The matched-logit selector tests hold the fit-only homogeneous local-logit payload and event decoder
family fixed while crossing all-report, fit-priority, periodic, Page, confidence, and innovation
schedules. They preserve parent thresholds, select static schedule parameters on A31-40 only, score
every native A/B row, and treat sender changes as a diagnostic rather than an invented single-hop
resource cost. Location C remains unopened until a later boundary is explicitly frozen.

The event-code selector tests cross two static and five adaptive scheduling mechanisms at three
matched report-rate ceilings. Every arm sends the same one-byte local state/direction code; tests
lock causal transition-hazard fitting, full-row incorrect-age accounting, whole-arm references and
the non-writing runner boundary. They use only consumed A/B data and never open location C.

The causal-decoder tests replay each selected innovation trace without changing a report, byte, or
causal cut. They compare the parent cache ridge, multiscale received-event histories, transition-
weighted and gated mixtures, and Markov mark/point-process filters in one matrix; timing-only and
within-node mark reversal stay diagnostics. Location C and all simulator/hardware claims remain
closed.

The Exathlon CPU-contention tests cross five frozen causal CPU-idle representations with the same
eight calibration mechanisms on two source-pinned small traces. They lock class-prevalence-adjusted
signal metrics, same-cut comparisons, task-signal versus calibration decisions, and a non-writing
CLI. This outcome-informed root-cause pilot is not fresh transfer, paid messaging, or role evidence.

The Exathlon system-calibration tests compare four distinct repairs in one paired development
matrix: direct system-max rolling/stochastic calibration, leave-one-out peer-protected familywise
updates, and a frozen Page/CUSUM statistic. They lock node-versus-system FPR identities, causal
prefixes, protection from own-score threshold inflation, full row retention, development-only
selection, and a non-writing CLI. Cross-node inputs remain uncosted diagnostics until a later paid
message task is explicitly constructed.

The Exathlon held-calibration tests lock the development-selected EWMA/system-max mechanism before
four large trace values are acquired. The config binds official commit-pinned Git blob identities,
nine complete candidate/control/ablation/privileged arms, all official CPU-contention intervals,
full case/block denominators, whole-arm gates, and a non-writing CLI. Labels were already consumed,
so this is value-held transfer rather than fully fresh confirmation.

The Exathlon sequential root-cause unit tests run three distinct causal mechanism families in one
paired matrix: repeated Page accumulation, bounded adaptive quantiles, and an empirical-rank
power-martingale diagnostic. They lock development-only selection, clean boundary resets, prefix
causality, strong-reference comparisons, complete consumed-transfer reporting, and a default
non-writing CLI. All six trace values and labels are consumed; this matrix diagnoses mechanisms
and chooses what merits a new evaluation boundary, but cannot provide confirmation or an ARL claim.

P1R state-space timing, train-only fitting, selector/decoder fairness, held-region structure, and
the non-writing continuation CLI are unit tests in `test_p1r_task_a.py`. The validation-only
persistent-fault tape, robust filter, causal replacement controls, full-denominator recovery
metrics, and non-writing Task-B CLI are unit tests in `test_p1r_task_b.py`.

The Room Climate residual-burst tests lock a fit-only signed int4x2 codec, exact one-byte
round-trip and saturation accounting, file-local causal residual state, matched token buckets,
stateless versus persistent reporting, received-mark-only sink history, and a non-writing CLI.
Its A/B factorial is explicit development evidence; it cannot open Location C or establish radio,
energy, role, firmware, hardware, or deployment claims.

The Room Climate task/domain tests replay five frozen one-byte mechanisms while crossing the
instantaneous target with 60- and 180-second class-pure causal trailing windows. They separately
compare an A-trained decoder with a chronological B-local diagnostic on the identical B33-44 rows,
preserve all report traces and full work, report every excluded row, and keep Location C unopened.
This is a consumed-development sensitivity analysis, not a reproduction of the source paper's
participant folds or evidence for selecting a mechanism.

The Room Climate delta-frontier tests cross periodic, stateless-innovation and persistent-burst
schedules at all three report ceilings under the fixed 180-second task. They select one whole
A31-40 work-feasible control per burst rate, recheck actual A/B report work, retain full paired
metrics, and bound residual opportunity with both an outcome-aware casewise family oracle and the
mathematical AP=1 ceiling. Neither ceiling is causal or a distillation target; Location C remains
unopened.

The spatial-event opportunity unit tests use synthetic fixtures to lock train-only robust
calibration, reserved-test poison invariance, native-coordinate density interventions, seeded
moving-Gaussian truth, the next-step causal decision cut, wrong-coordinate and illegal-oracle
boundaries, source-scoped gates, matched analytic work, and a non-writing CLI. The explicit pilot
uses public Intel/Freiburg files only after a clean-tree source-identity check; it is not a unit-test
workload and cannot establish native-event, finite-hop, energy, latency, role, or hardware claims.

The finite-hop spatial-event unit tests lock the outcome-blind native-coordinate radio proxy and
BFS data tree, fixed-size integer moment and exact top-k wire formats, keyed frame-loss pairing,
full-frame/retry/listen accounting, next-step decision cut, target-poison prefix invariance,
source-scoped task/compression gates, and a non-writing CLI. Its explicit Freiburg run reuses the
already-consumed validation split and synthetic event truth. It is an analytic no-contention
transport pilot, not measured radio, energy, native-event, learner, role, firmware, or hardware
evidence.

The reporter-lease unit tests lock validation-blind cadence fitting, the strongest whole
static/round-robin fit reference, full-replacement lease expiry, matched same-cadence controls,
the three unique effective density/budget cells, fail-closed gain retention, and a non-writing
CLI. The explicit run reuses consumed Freiburg validation events and tests a fixed multirate
control mechanism; it is not autonomous role intelligence, a native event, a learner, measured
radio/energy, simulator, firmware, or hardware evidence.

The censored-belief unit tests lock fit-only train-resampled backgrounds, native-value poison
invariance, exact parent trigger behavior, known-silence receive-window charging, model-content
identity, change-only assignments, causal no-backfill, bounded fit gates, and a non-writing CLI.
The diagnostic is synthetic-event development evidence and cannot establish a native event,
measured radio/energy, role, learner, firmware, or hardware claim.

The temporal-evidence unit tests compare the complete FIR/EWMA/two-sided-CUSUM roster on shared
fit semantics. They lock background-only calibration, future-poison causality, four-step
responsibility dwell, explicit activation/deactivation, paid finite-hop slot accounting, separate
task/system gates, full phase/seed/cell denominators, and a non-writing CLI. This post-fit
exploratory matrix cannot establish validation, native-event, radio/energy, role, or hardware claims.

The temporal-summary rework crosses those six fixed filters with cadence-8 moment aggregation,
exact top-k aggregation, and batched explicit transitions. Tests lock the 6×3×72 denominator,
whole-arm raw cadence-8 reference, phase and cell task gates, frame/receive-window work gates,
claim boundaries, and a non-writing CLI. It remains post-fit exploratory evidence.

The temporal-summary consumed-validation tests freeze the fit-selected EWMA/moment arm before any
validation outcome, then run it beside fixed exact-codec, FIR, raw-score, wrong-coordinate, and
past-only node-lag diagnostics on the same seed/phase/cell/loss matrix. They lock train-only model
identity, whole-arm raw references, full denominators, pooled frame/listen gates, root-cause axes,
and a non-writing CLI. The explicit replay uses already-consumed Freiburg validation innovations
with synthetic event truth; diagnostics cannot replace the primary arm after outcomes, and the
result is not fresh confirmation, a native event, measured radio/energy, role, or hardware evidence.

The contiguous-temporal root-cause tests preserve chronological outer-train innovations and split
them into a calibration prefix and later tune suffix. On identical paired cases they cross raw,
iid-calibrated EWMA, contiguous EWMA/FIR, combined Shewhart-EWMA, and AR(1)-residual CUSUM with
both moment and exact-top-k decoders. The matrix localizes data-semantic, onset-inertia, mechanism,
decoder, and work failures without reading Freiburg validation or test values; its CLI is
non-writing unless explicitly run after a clean method commit.

The predictive-belief tests hold that same train-only case matrix fixed while comparing
position-only, alpha-beta, Kalman position/velocity, posterior expected-capture, and generalized
information-gain selectors behind the same paid finite-hop moment codec. They lock contiguous
fit/tune separation, future-poison causality, no-loss analytic/transport parity, whole-arm raw
references, full phase/seed/cell denominators, frame/listen gates, and a non-writing CLI. Hidden
current event state and future cadence-optimal actions are diagnostic ceilings only; this matrix
cannot establish native-event, validation, role, measured-radio, energy, firmware, or hardware
claims.

The spatial rank-likelihood unit tests cover tie-neutral ranks, missing-station masks,
row-weighted fitting, partial observations, robust trimming, model identity, and public-geometry
prediction. The primitive is a train-fitted decoder; using it does not itself authorize a dataset
partition or establish a spatial-task result.

The Freiburg spatial-likelihood root-cause tests compare direct exact-top-k, weighted centroid,
weighted medoid, Gaussian template, and three independently fitted rank-distance estimators on
the same current top-k payload. They lock the causal cadence cut, missing-station fit semantics,
paired environment identity, fixed direct reference, full phase/seed/cell denominator, and a
non-writing CLI. The explicit matrix is train-only and analytic; it carries no work, native-event,
learner, simulator, firmware, hardware, radio, energy, or role claim.

The Örebro adapter unit tests lock the author archive's CSV semantics, nominal `3×3×3`
cell-center derivation, whole-experiment condition split, native timestamp jitter, and explicit
negative calibrated concentrations. Its source integration checks open only train/validation logs;
experiments 4 and 10 remain unopened until an explicit test transition. The derived cell geometry
is a sensing prior, not surveyed coordinates or measured radio/deployment evidence.

The Örebro native-event pilot tests lock continuous within-experiment bout state, train-only
threshold/fusion/static/persistent selection, pre-block reporting, equal continuous sensing/report budgets,
casewise whole static/round-robin references, nominal-cell metrics, and a non-writing CLI. The
explicit pilot uses already-consumed experiments 5 and 7 only for development diagnosis;
experiments 4 and 10 remain unopened, and proxy operations are not measured energy or latency.

The Örebro spatial-likelihood root-cause tests cross feature, per-node calibration, rank-distance
model, temporal accumulation, reporter-budget, and four strong-control axes under a single
source-cell-balanced leave-one-experiment-out selection rule. They lock current-reporter-only
decoding, nested train-fold bout-threshold fitting, one fixed whole validation reference, post-outcome
diagnostic isolation, equal sensing/report payload, and a non-writing CLI. The explicit matrix may
read only already-consumed experiments 5 and 7 after the method commit; experiments 4 and 10 stay
unopened. Nominal-grid proxy compute is not measured latency, energy, radio, deployment, learner,
role, simulator, firmware, or homogeneous-sensor evidence.

The Örebro release-semantics audit uses only pre-release samples to detect network-wide exact-value
holds before any change detector is compared. Boundary jumps and environmental channels are
corroborating diagnostics only. A flagged stream remains visible as data-quality stress evidence but
is not silently used to fit a continuous-onset primary; experiments 4 and 10 remain unopened.

The Örebro release-detection root-cause tests run five distinct causal detector families in a
54-spec shared matrix, fit alarm thresholds only on pre-release scores, and separate local detector
quality from static, round-robin, and all-node-local alarm reporting. Every offset remains in the
false-alarm/miss/delay denominator, simultaneous alarms are all charged, experiment 9 is a separate
quality-stress row, and experiments 4 and 10 remain unopened.

The Örebro duplicate-suppression tests compare score-weighted shared-slot backoff, a
node-disambiguated priority timer, train-budgeted score censoring, unsuppressed local alarms,
fixed static reporting, and round-robin reporting on identical cases. They lock collision loss,
next-block retry, peer overhearing, ACK/frame/listen ledgers, train-only mechanism selection, and a
non-writing CLI. The transport is an analytic single-hop mutual-overhearing model, not measured
radio, energy, BLE, latency, firmware, hardware, active sensing, learner, role, or deployment
evidence; experiments 4 and 10 remain unopened.

The Örebro spatial-contention tests compare nominal-grid, public-hash, and train-first-crossing
color schedules in one paired matrix while retaining the uniform-backoff, unique-timer, and fixed
static controls. They lock public-grid edge separation, every cyclic color-slot phase, train-only
selection, collision/suppression semantics, separate protocol axes, and a Nordic-datasheet current
proxy that cannot be called measured application energy. Network-seed repetitions of deterministic
color/static rows are explicitly not counted as independent task units. This is
post-consumed-validation analytic development evidence; experiments 4 and 10 remain unopened.

The Örebro spatial-contention confirmation tests freeze the train/consumed-validation-selected
grid-K4 phase-1 schedule, held-condition experiments 4/10, exact detector state, whole-arm static,
unique-timer, uniform-backoff and public-hash controls, and a dual-reference gate. Dry execution
cannot open the test partition. Symbolic positive-coefficient checks supplement the datasheet proxy;
neither nominal sensing-grid adjacency nor a successful analytic test may be called a measured
interference graph, a new graph-coloring MAC, measured energy, firmware or deployment evidence.

The Örebro contention-diagnostic tests localize the held-condition failure before changing the
task, and compare ten mechanisms in one exactly paired matrix: the frozen grid schedule, compact
and train-fitted unique timers, literal and public-population Sift, uniform restart, feedback tree
resolution, retained controls, and fixed static reporting. They lock Sift's increasing geometric
distribution, keyed order invariance, explicit feedback accounting, train-only priority fitting,
event-conditioned same-slot diagnosis, whole-arm Pareto comparisons, and a non-opening/non-writing
CLI. All ten source experiments have already been consumed, so an explicit run is post-test route
diagnosis—not fresh confirmation, measured radio/energy, firmware, deployment, learner, or role
evidence.

The Örebro contention-completion tests add the previously implemented train-first-crossing K2/K3/K4
color controls and a train-priority-prefix/literal-Sift tail family to the exact parent pairing.
They lock the earlier mapping identities, first-crossing-only fitting, the K=4 reporter-budget and
maximum-fit-contender K=7 prefixes, idle-window accounting, order-invariant keyed tail contention,
parent-row references, and a non-opening/non-writing CLI. This is the final consumed-data control
audit for fixed coloring as the project's primary route; it explicitly does not claim that all MAC
research is exhausted or provide fresh, measured-radio, energy, hardware, learner, or role evidence.

The reporter-lease phase tests freeze the selected cadence before shifting counterfactual event
onset through all eight relative phases. They lock exact reproduction at aligned phase zero,
complete phase/seed/cell/arm denominators, no per-phase refit or selection, fail-closed robustness
gates, and a non-writing CLI. The explicit diagnostic uses consumed validation background and
synthetic events; it cannot establish a native event, deployment, role, measured radio/energy,
simulator, firmware, or hardware claim.

The event-triggered reporter-renewal tests lock node-local threshold/change/max-silence triggers,
fit-only delta selection over every onset phase, persistent versus reset sink state on an identical
paid uplink, a wrong-coordinate control with the same uplink, full phase/seed/cell denominators,
whole static and strongest fixed-lease controls, retry-inclusive frame accounting, and a non-writing
CLI. The explicit run remains a consumed-validation synthetic-event pilot; it cannot establish a
native-event, learner, role-necessity, measured radio/energy, simulator, firmware, or hardware claim.

FoG-STAR source identity, outcome-blind subject routing, native NaN retention and reset-safe
development parsing are unit tests in `test_fog_star.py`. They use synthetic CSV rows and never
open the retained test-subject outcomes; real-source profiling is an explicit evidence command.
Reset-safe causal windows, frozen time/frequency features, fit-only ridge-logistic models,
whole-subject opportunity metrics and the non-writing screen CLI are unit tests in
`test_fogstar_event_opportunity.py`.

The FoG-STAR paid-router unit tests lock fit-subject LOSO rich-loss targets, own-buffer low-rate
features, one-byte local bids, outcome-poison action invariance, whole matched-work controls, the
separately costed all-node direct diagnostic, and a non-writing CLI. They do not open test subjects
or claim sensing, measured latency/energy, clinical performance, spatial deployment, or roles.

The FoG-STAR paid-router confirmation tests lock the outcome-gated held-subject parser, exact frozen
parent and model identities, fit/test-only window composition, six-subject metrics, test-label
action invariance, and a non-opening/non-writing CLI. The real held-subject pass is a single explicit
evidence command after a clean method commit; it is never run by a test suite.

The FoG-STAR expert-correctness tests lock the fit-only parser, strict outer/inner subject LOSO,
expert-specific local and all-node causal heads, event-balanced weighting, held-label action
invariance, a conservative whole-control reference, matched analytic work, and a non-writing CLI.
They decode neither consumed tune nor test outcomes and provide exploratory method evidence only;
they do not establish clinical, role, spatial, measured latency/energy, firmware, or hardware claims.

The FoG-STAR task-fusion tests lock strict outer-subject fit-only evaluation, node-specific direct
controls, all-node low-rate/rich task predictors, held-label and peer-feature information cuts,
the eight-subject onset denominator alongside all eleven primary subjects, analytic work, one
whole reference, and a non-writing CLI. Fusion arms are information ceilings and do not establish
paid communication, deployment, clinical, role, measured latency/energy, firmware, or hardware.

The FoG-STAR calibrated-late-fusion tests lock outer/inner subject separation, inner-OOF node
probabilities, Platt calibration, a four-probability stacker, minimax convex shrinkage, held-label
poison invariance, complete primary/onset denominators, one whole fixed reference, analytic
12-byte/window accounting, and a non-writing CLI. The pilot remains an unaccounted information
diagnostic and does not establish paid communication, deployment, clinical, role, energy or hardware.

The FoG-STAR robust raw-pooling tests lock the consumed-development boundary, parent raw-mean
reproduction, available-node median/logit pooling, inner-OOF raw shrinkage, a single high-conflict
fixed-node fallback family, held-label poison invariance, complete subject/onset denominators,
same-cut disagreement diagnostics, identical analytic 12-byte/window payloads, and a non-writing
CLI. This bounded post-outcome diagnostic can select a transferable hypothesis but cannot establish
fresh FoG-STAR, paid communication, clinical, role, deployment, measured latency/energy or hardware
evidence.

The FoG-STAR persistent-router unit tests lock outer-LOSO fit-only cadence selection, held reporter
state, a matched reset-state ablation, exact reproduction of the parent direct bidder, tune-outcome
action invariance, analytic work accounting, and a non-writing CLI. This is development evidence
only; the tests neither open held-out subjects nor establish a deployed role or energy claim.

The FoG-STAR event-triggered-router tests lock local-only risk-change/max-age messages, segment and
availability resets, nested fit-only trigger selection, a same-transmission coordinator-cache
ablation, exact parent direct/fixed reproduction, outcome-poison invariance, and a non-writing CLI.
Every node still pays low-rate risk compute each window, so this layer tests only communication and
action persistence; it does not claim sensing, compute, measured energy, spatial deployment or roles.

The July-frozen FlockLab selected-route rule, decision cut, matched modeled work, privileged
diagnostic boundary, and non-writing CLI are unit tests in
`test_p1r_flocklab_cross_month.py`. Exact public-archive identity and common-roster parsing are
integration tests in `test_flocklab_sky_trace.py` and skip when the local archives are absent.

The consumed-month reset KL-UCB/KL-UCB+ pilots, selected-route causal update, identity control,
complete October/November denominators, and non-writing CLI are unit tests in
`test_p1r_flocklab_online_feedback.py`. The consumed-month run is exploratory method selection;
it cannot serve as a fresh cross-month confirmation or open December by itself.

The FlockLab native packet-semantics unit tests lock the 32/68 packet cut, 36 second-hop and 24
broadcast/report variants, matched 32-transmission information budget, risk denominators,
root-cause diagnostics, and non-writing CLI. The packet adapter integration test reopens the same
hash-bound public archive and proves that every retained 100-bit stream binds the aggregate PRR
trace. The explicit matrix uses only consumed October-December data and a measured-link
counterfactual route task; source broadcasts and report payloads are simulated protocol actions,
not recorded multihop traffic or measured RX, latency, energy, BLE, deployment, or hardware.

The receiver-driven FlockLab unit tests lock current local reception, prioritized fallback,
dummy-listener and duplicate-forwarding controls, retry capacity, receiver-correlation rotation,
the exact 32-probe plans, consumed-data boundaries, and a non-writing CLI. The explicit pilot
pairs native simultaneous first-hop receptions with cyclically aligned relay sender slots; it is
an exploratory task/work decomposition, not recorded multihop traffic or a measured contention,
airtime, energy, BLE, deployment, role, firmware, or hardware result.

The adaptive receiver-set tests lock exact block and temporal listener budgets, fit-only source
responsibility, causal expected-anypath activation, selective retry accounting, native-link
suppression sensitivity, consumed-data boundaries, and a non-writing CLI. The matrix separates
source heterogeneity from time-varying selection under equal extra-listener budgets; its second-hop
and suppression links remain counterfactual templates rather than one recorded network timeline.

The native burst-feedback tests lock an exact six-source packet budget, a noncausal per-packet
action-space oracle, next-packet ACK visibility, bounded 1/2/4/8/16-packet responsibility leases,
sparse and static-fill controls, separate lower-bound feedback accounting, and a non-writing CLI.
Reliable reverse ACK delivery is an optimistic causal ceiling; it is not a replayed reverse-link,
contention, airtime, energy, deployment, firmware, hardware, or fresh-data result.

The December KL-UCB+ confirmation's official outer-file identity, pre-frozen 24-node roster,
scientific gate, and non-opening structure-preflight dry run are unit tests in
`test_flocklab_fresh_source.py`. The real archive preflight is an integration check added only
after its SHA-256 and internal member structure are frozen; neither layer runs a policy.

The December confirmation reducer, full 100-test denominator, unchanged July recipe, whole-arm
modeled-work equality, standard-KL diagnostic, information boundary, and non-writing CLI are unit
tests in `test_p1r_flocklab_fresh_confirmation.py`. The real December policy run is a single
explicit evidence command and is never part of a test suite.

The consumed-month factorized selected-hop teacher's simultaneous action cut, post-action
component update, shared relay-to-sink history, identity control, full denominators, matched
selected-route work, admission-ineligible global boundary, and non-writing CLI are unit tests in
`test_p1r_flocklab_factorized_teacher.py`. Its three-month real replay is one bounded headroom
diagnostic, not a deployable or fresh-evaluation claim.

The paid relay-to-sink probe frontier's keyed nested Bernoulli observations, no-current-first-hop
cut, Beta posterior, wrong-identity pairing, four frozen budgets, six seeds, full denominators,
fixed task/probe/dummy transmission capacity, privileged ceiling, and non-writing CLI are unit
tests in `test_p1r_flocklab_paid_probe.py`. The real frontier uses consumed months only and cannot
open January or establish hardware, BLE, latency, energy, or deployment claims.

The persistent periodic-probe successor's July-only cadence selection, fixed incidence-weighted
64-probe refresh, held causal state, equal-cost uniform control, no-persistence and identity
ablations, exact per-test work, full consumed denominators, and non-writing CLI are unit tests in
`test_p1r_flocklab_persistent_probe.py`. It is a bounded consumed-data pilot, not fresh,
deployment, physical-energy, or hardware evidence.

The analytic belief-margin probe-or-hold successor's July-only threshold selection, legal held
posterior input, 2/8-step dwell, forced-schedule identity/state ablations, full whole-arm reference,
exact per-test work, denominators, and non-writing CLI are unit tests in
`test_p1r_flocklab_belief_margin.py`. It cannot open fresh data unless every consumed-month gate
passes.

The OPPORTUNITY historical-core replay config, strict result derivation, S1/S2-only boundary, and
non-writing CLI are unit tests in `test_p1r_opportunity_pair_replay.py`. The multi-minute nested
OOF replay itself is an explicit evidence run and is never part of a test suite.

The MHEALTH multi-rate compute-acquisition recipe, reset-safe windows, local-only shared bidder,
counterfactual utility extraction, alignment control, and non-writing CLI are unit tests in
`test_mhealth_compute_acquisition.py`. Its nested LOSO pilot is an explicit bounded evidence run,
not a test-suite workload.

The paid-tiny-union acquisition-conditioned reference, fixed-k conditional utility estimator,
information boundary, and non-writing CLI are unit tests in
`test_mhealth_paid_tiny_union_aco.py`. Its nested LOSO task-headroom run is explicit evidence and
does not yet admit the extra request/response latency or network work.

The OPPORTUNITY sequential-anchor information cut, conditional-loss estimator, run-local
alignment control, historical-core binding, and non-writing CLI are unit tests in
`test_opportunity_sequential_acquisition.py`. The S1/S2 nested replay is explicit evidence; S3/S4
and second-round network latency stay outside this pilot.

Hardware-host tests use fixtures and subprocess construction; they do not authorize flashing,
powering, BLE activity, or measurement. Long-run and confirmatory names describe test scope, not
permission to regenerate evidence.

The message-aware runtime parser is a unit test. Its standalone firmware contract, bounded runner,
and deterministic shape/occupancy matrix are hardware-host tests because they validate build and
board-execution boundaries without flashing during the test suite. The compact active-state schema
is confirmatory metadata hygiene. The batch-4 frontier reducer and runner are also hardware-host
tests; their suite path checks only frozen matrix construction and synthetic accounting.
The profile-only one-layer map-reduce parity, reducer, and non-writing runner are hardware-host
tests for structural transfer; the suite never flashes a board or writes retained evidence.
The schedule-rule reducer is hardware-host because it validates a fixed scratch/cardinality choice
against synthetic capture rows; its test path performs no build, flash, or retained-result write.
Its paired runner fixture additionally locks the three initialized plus two trained artifact roster,
the ten batch-2/batch-4 cells, and 30-boot bracket order without touching a board.
The operator-call cost-model diagnostic is hardware-host because it consumes retained no-RF cycle
profiles. Its tests fit only the pre-rule frontier, score the already-consumed held-out cells, and
keep dry-run non-writing; the retrospective result cannot count as prospective runtime evidence.
The prospective operator cost-model validation is hardware-host because its reducer and runner
freeze two new deterministic shapes, one- and two-layer operators, a batch-2/batch-4 bracket, and
the already-fitted two coefficients. Tests materialize deterministic headers and inspect build
commands, but never flash a board or write retained evidence.
The dense-primitive decomposition is hardware-host because it profiles the exact Cortex-M4 CMSIS
row grouping used by the runtime. Its tests freeze ten already-consumed layer positions, equal
four-row work, 24 retained whole-operator comparisons, parser strictness, and build flags; tests
do not flash a board, open a new task/shape outcome, or write retained evidence.
The in-context stage-accounting diagnostic is hardware-host because its parser and reducer attribute
packing, dense, reduction, and finalize cycles across 12 already-consumed operators. Its tests only
materialize deterministic headers, inspect build commands, and score synthetic captures; they do not
flash a board, open new task/shape outcomes, or write retained evidence.

Every retained `test_*.py` file belongs to exactly one list in the root `Makefile`. Repository
hygiene fails on an unclassified or multiply classified test, so `test-long` is not a catch-all
for historical files.

The BattLeDIM continuous-model unit tests cover fit-prefix isolation, exact-K selector cuts,
selected-only pairwise/covariance statistics, the primary-source MRE location rule, and selection
switching diagnostics. The retained full-year mechanism matrix is an explicit evidence run and is
never executed by a test suite.

One-shot experiment tests were removed when their retained raw results entered the single index
and their reusable primitives were already covered by unit or integration tests.

The Intel selector/decoder attribution integration tests freeze reporter actions before decoding,
give every reference the same full/diagonal choices, distinguish own-arm from common unreported
masks, and break synchronous cross-node dependence without crossing fit/select/audit boundaries.
Its 88-row synthetic matrix and CLI test are deterministic; neither opens fresh data nor writes a
scientific result.

The directed Intel link unit tests preserve asymmetric published PRRs, deterministic
bidirectional-ETX paths, arm-order-independent keyed outcomes, ACK/retry/dedup accounting and
fail-closed hop bounds. The extension tests add validation-rate and reliability-constrained trees,
route-comparable edge-keyed outcomes, delayed paid sink receipts, next-step ACK-age state and exact
forward/feedback accounting. They model aggregate-IID sensitivity only, never a native radio trace.

The Intel aggregate-link integration tests cross the frozen event/reference action traces with
two bounded ETX trees, full/diagonal decoders, ACK retry counts, maximum-age heartbeats, a static
local ETX trigger penalty, and legal/illegal silence interpretations. They lock sink-visible cache
semantics, identical keyed transport across decoder arms, full work/failure/latency reporting, the
open-loop sender boundary, parent-ceiling reproduction, and a non-writing CLI. The retained pilot
uses consumed temperature data and published whole-deployment PRR aggregates; it is not native
packet, contention, energy, fresh, role, firmware, hardware, or deployment evidence.

The Intel load/feedback frontier integration test freezes the full reference-by-decoder-by-route-
feedback factorial, fixed multibeam route selection from validation rates only, whole-arm selection,
strict work/failure guards and a non-writing CLI. The scientific matrix is an explicit evidence run,
not a test-suite workload.

The Intel receiver-belief unit test covers sender-side probabilistic sink state, bounded-mixture
conditioning on delayed paid block feedback, analytic fit-budget accounting, expected-age
starvation guards, semantic-keyed broadcast outcomes, and exact forward/feedback work joins. It
uses synthetic fixtures only; consumed-data pilots and factorials remain explicit evidence runs.
The companion receiver-belief factorial unit test freezes the bounded candidate/control roster,
whole-arm selection, fail-closed scoring, exact parent-row projection, and a source-free,
non-writing CLI. The 288-row consumed-data matrix is never run by the test suite.

The Intel selector-decoder v2 tests pair full and diagonal Kalman decoders on exact frozen action,
semantic-packet, delivered-mask, transport, work, and denominator traces. The formal matrix is a
five-minute mechanism-select diagnostic; unit tests use synthetic fixtures and a source-free dry
runner, and never open consumed-audit data or execute the scientific matrix.

The Intel dynamic receiver-teacher tests freeze three privileged global opportunity ceilings,
the same-step H12 report and expected-path-work envelope, exact previous-step receipt visibility,
modeled no-feedback state, full-decoder batch replay, and source-free dry execution. The tests use
synthetic data only. The explicit five-minute matrix is never part of a suite, and no teacher is
admission-eligible or evidence for native radio, feedback cost, deployment, or system performance.

The Intel dynamic receiver-delay tests freeze closed-loop d=1/4/8 information-delay ceilings,
including d=1 exact-teacher parity, delayed causal visibility, H12 envelope preservation, and exact
full-decoder replay. They do not model or charge a physical feedback protocol and are never
admission-eligible. The companion experiment test locks the five-minute 48-row design matrix,
parent action hashes, delay-recovery decision, and source-free dry runner.

The Intel paid delivery-receipt tests pair a dense physical receipt cost control with a
receipt-conditioned bounded sender belief. They lock exact reverse paths, application-receipt versus
hop-ACK semantics, next-ordinal visibility, receipt-absence Bayes conditioning, H12 count/work
envelopes, combined per-node accounting, and exact full-decoder forward replay. Global score
admission remains privileged and aggregate-IID links are not native packet evidence.
The companion experiment tests freeze the 64-row consumed-design factorial, distinguish receipt
information from dense feedback work and exact-teacher gap recovery, and keep the default runner
source-free and non-writing.

The ChirpBox active-link-monitoring unit test pins the official CC-BY source identity, the
pre-acquisition chronological boundary, fixed SF7/480 MHz task, and real 20-probe transmitter-column
action unit. It also proves that the generic downloader cannot access the deferred source. No source
bytes, later time range, model, scientific result, firmware, or hardware action are opened by tests.

The ChirpBox active-monitoring mechanism tests compare static, cyclic, age, uncertainty,
innovation-age, and privileged current-matrix selectors under matched hold and fit-only AR decoders.
Synthetic fixtures lock receiver-by-transmitter orientation, exact four-column/20-packet work,
causal fit isolation, deterministic actions, and the oracle ceiling; no source data are read.

The ChirpBox selector-decoder factorial tests freeze each action trace before replaying hold, AR1,
or fit-only spatial-covariance decoders. They also lock fit-only age-exponent/shrinkage selection,
causal route-value sampling, route-regret parity, privileged-oracle typing, and future-prefix
invariance on synthetic matrices only.

The ChirpBox root-cause experiment tests freeze the 9-selector by 3-decoder fit/select matrix,
shared action/work identity, paired chronological comparisons, opportunity versus deployable
decisions, and a source-free/non-writing default runner. Synthetic matrices only are used in tests.

The ChirpBox bounded-rework unit test factors low-rank decoding, route-aware coverage, and a
sequential analog selector/decoder on synthetic matrices. It locks fit-only calibration, exact K4
work, current/future information cuts, explicit admission ineligibility for unaccounted sequential
feedback, source-free dry-run behavior, and the repository line limit.
