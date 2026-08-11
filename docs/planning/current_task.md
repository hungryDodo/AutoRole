# Current Task

## Goal-Alignment Decision: Capability Is Ahead Of Learned-Role Evidence

Keep three claims separate. The execution-capability claim is strong: the shared recurrent actor,
five-dimensional continuous latent/action boundary, QAT/int8 export, Python/C++ parity, five-board
program/verify/runtime harness and PPK2 energy loop all work. The group-benefit claim is not yet
closed: the deployed five-board image executes the model and exchanges host-relayed messages, but
no retained real-task experiment yet shows that a learned dynamic local policy beats matched
static/no-role/local-only baselines on the boards. The learned-robustness claim is also open:
loss/delay/disconnect/recovery plumbing passes, while task quality under a persistent fault and
locally realized recovery has not passed a frozen gate.

Use the following evidence ladder. Do not skip levels or promote an upper bound:

1. `C0--C1` (closed): local-only actor interface, continuous Q7 latent/action execution, exact
   integer parity, trained image on five boards, topology/fault transport smoke and measured
   resource/energy instrumentation.
2. `C2` (partly closed): a task must contain state-dependent group-information headroom. The
   OPPORTUNITY target-aware oracle passes this level; Indoor Fire, MetroPT, LWSNDR, KAIST and the
   first controlled reliability route have frozen negative or unsuitable outcomes.
3. `C3` (open): an allowed-local policy must realize that headroom and beat train-frozen static,
   round-robin and local references. OPPORTUNITY additive v1 and static-anchored additive residual
   v2 both fail.
4. `C4` (open): after C3, CTDE/MARL must beat no-role RMAPPO, IPPO/supervised selection and the
   retained hand-coded controller under paired schedules.
5. `C5` (open): the frozen policy must retain task quality under sensor/link/node faults and recover
   without critic-only truth or current/future information.
6. `C6` (open): the exact frozen model must reproduce the group-quality and recovery ordering on
   five physical MCUs; USB relay may prove MCU execution, but direct-radio and energy claims remain
   separately labelled.

The current defensible project claim is therefore a deployable, resource/energy-aware CTDE/MARL
framework with a continuous role-action interface and fault-capable execution harness. Do not yet
claim that learned continuous roles outperform static scheduling, that the current actor is
canonical RMAPPO, that USB relay proves direct-radio autonomy, or that transport recovery proves
learned task recovery.

Rank the next bounded routes as follows:

1. **One final OPPORTUNITY pair-interaction feasibility route.** Replace the already-rejected
   additive family with a frozen two-dimensional reporter embedding and explicit target-side
   bilinear score over all six K=2 pairs. Keep the same S1/S2 nested split, decoder, local timing,
   static/RR/local references, metrics and stop thresholds; add the eight-scalar control payload
   and target compute honestly. The first budget is design/tests only. Formal execution requires a
   separately frozen lifecycle audit, may not read S3/S4, and failure ends the OPPORTUNITY dynamic
   selector route without width/depth/seed/ridge sweeps. A pass only authorizes one frozen final
   selector and independent S4 governance; it does not directly authorize MARL or deployment.
   The design-only contract and pure algebra are now implemented. Four reporters each expose a
   shared two-dimensional local embedding; the target scores all six unordered pairs with a
   target-specific symmetric 2x2 bilinear matrix plus the frozen pair bias. Exact tests prove a
   non-additive utility table is representable, zero interaction reproduces static, and forbidden
   teacher/current-target fields are absent. The train-only fit is now frozen before S1/S2 access:
   teacher-specific eight-group weights feed a supervised joint-moment eigenspace initializer,
   exact three-parameter interaction ridge, and eight deterministic CPU/float64 Adam epochs. The
   earliest strict train-MSE improvement is selected from zero, spectral and fixed-epoch states.
   Pure synthetic tests close gradients, determinism, recovery and exact zero fallback. Formal
   S1/S2 execution remains unauthorized until the unchanged metrics, source snapshot and lifecycle
   attacks are bound; S3/S4 remain forbidden.
2. **Controlled state-dependent information/fault benchmark.** If the real-data route fails, use a
   new-version task whose hidden regime changes which local reports are useful, while actors see
   only causal local history and prior acknowledgements. First require a nondeployable oracle and a
   causal hand-coded controller to beat static under equal communication opportunity; only then
   train CTDE. This can validate mechanism and recovery but must remain labelled synthetic rather
   than real-topology evidence.
3. **Systems contribution in parallel.** Continue exact-QAT engine scheduling, Flash/SRAM/latency/
   energy Pareto, five-node reproducible deployment and signed DFU/rollback. This route has the
   strongest current evidence and remains the paper fallback, but it cannot substitute for C2--C5.

## Immediate Gate: Exact-G Kernel Energy Comparison

The release frontier, bounded G quality replication and the exact-G cross-kernel comparison are
closed.
Do not spend more seeds on this quality route. The node-3 digital harness is confirmed and the
service-reflash/capture path is working; it is not a human action or blocker. Scalar, direct-SMLAD
and CMSIS marker images now bind the same fold-0 QAT checkpoint and exported weights. Host
certification covers 1,976 scalar/direct/CMSIS tile/batch cases at exact 0 LSB. Role-matched
inference is 713.312/510.786/292.572 uJ per operation for scalar/direct/CMSIS; CMSIS is retained.
Do not repeat these three kernel points. The minimal CMSIS tile screen is now complete at the same
exact weights and message batch 2. Tile 4/16/64 role-matched inference is
`384.333/292.572/269.553 uJ/op` over `24.246/17.683/16.155 ms`; accumulator scratch is
`32/128/512 B`. Tile 64 saves 7.87% energy versus tile 16 for 384 B more accumulator and is the
preferred exact-G point when that SRAM is available. All values remain `Calibrated=0`, single-cycle
and provisional; no radio or paper-grade absolute-energy claim is allowed. Do not add a
message-batch PPK sweep to the one-neighbor marker workload.

## Focus

The active host-only route is now the one OPPORTUNITY local-observation selector feasibility gate
authorized by the completed five-location task-information upper bound. UCI dataset
226 is locally source-bound by its 306,636,009-byte archive and SHA-256 `3df913b5...f1d0`.
`BACK/RUA/RLA/LUA/LLA` are five native upper-body IMU nodes with the same 13 channels; labels,
shoes, object, ambient and UWB fields are excluded. The processed artifact has shape
`869387x5x13`, fingerprint `047f0d90...6f73`, and 12/6/6 run-safe train/validation/test segments.
The frozen S3 upper-bound gate passed; it does not yet prove that an allowed-local selector can
realize the oracle schedule. S4 remains held out. PPK2 stays off. The user has reconfirmed the
node-3 D0--D7 wiring is correct. Later exact-probe recover/program/verify and valid marker captures
supersede the earlier ambiguous source-window diagnosis. There is no current SB40, VOUT,
digital-wire or probe action for the user; PPK2 is off between bounded captures.

The single frozen S1/S2 selector execution is now complete and RED. Its result and captured stdout
were byte-identical at SHA-256 `c468a28f...c127`; stderr was empty, the internal canonical result
SHA is `cd50d82d...75e3`, and S3/S4/test remained unopened. The train-static arm is the frozen
reference at loss `0.0425857`; the shared additive bidder is worse at `0.0440970`, a relative gain
of `-3.5487%`. It wins only `4/60` correlated cells, `0/12` runs and `0/6` folds. The target-aware
oracle still improves the same reference by `16.1198%`, and the learned pair changes on
`18122/35815` eligible transitions, so the task contains counterfactual headroom and schedule
variation but this allowed-local additive scorer does not capture useful pair utility. The frozen
decision is `reject_v1_shared_additive_scalar_bidder_only`. Do not rerun, retune or reopen S3; S4
remains sealed. This is a valid negative for the additive scalar decomposition, not evidence that
every target-side pair scorer or prior-window selector is impossible, because additive bids cannot
represent pair synergy, redundancy or conflict.

The post-v1 route review ranks a static-anchored additive residual v2 first, a two-dimensional
bilinear reporter embedding second and a systems-only MCU engine Pareto pivot third. Only v2 has
received one bounded S1/S2 train-only implementation budget. For outer fold `h`, its immutable
target/pair bias is the negative 10-group nested-OOF group-macro pair loss; the residual target is
the original privileged utility minus this exact bias, and execution enumerates all six pair scores
`bias_h[target,pair] + bid_r + bid_s`. A zero residual must reproduce outer train-static exactly;
identity and clock controls use the same bias. It keeps four scalar bids and exact K=2 but adds
target-side storage for 30 constants and six-edge enumeration, so no compute or energy equality is
claimed. Thresholds, decoder, splits, 256 temporal shifts and kill action remain unchanged. Any
failed conjunction ends this whole static-anchored residual family without a seed, ridge, scale or
threshold sweep and without S3/S4 access.

The one frozen residual-v2 S1/S2 execution is complete and RED. It ran once from clean commit
`3ebc64a` with source snapshot `78842ae...ec09`; result and captured stdout are byte-identical at
file SHA `94ae25a5...eceb`, stderr is empty and the internal result SHA is
`58acd404...f8d3`. S3/S4/test remained unopened. Static remains best at loss `0.0425857`; residual
v2 reaches `0.0435467`, or `-2.2565%` gain, although it improves the frozen v1 ablation by 1.2922
percentage points. It wins only 9/60 cells and no run or fold; its 51.93% pair-change rate therefore
does not translate to utility. The oracle still gains 16.12%, so this is a valid negative for the
static-anchored shared additive residual family, not absence of task information. The frozen
decision is `reject_static_anchored_additive_residual_v2_family`: do not retune/rerun, reuse S3,
open S4 or enter Q7 deployment from this route.

The systems-side release certificate now binds a current-firmware rebuild rather than the stale
retained snapshot. The same 48 explicit multi-axis candidates bind source snapshot
`ef60634c...661c`; 28 remain within the 32 KiB reserve, with the tightest CMSIS point only 208 B
above it. The certifier independently recompiles all eight scalar/direct/CMSIS tile/batch variants,
replays 1,976 integer cases at exact 0 LSB and rejects caller-zero, library, wrapper and include-
shadow substitution. This qualifies current target-build resources plus host Q7 functional
equivalence only; boot, Cortex-M4 timing, measured energy and stability remain separate gates.
Whole linked static SRAM already contains stack and workspace reservations and must not be
double-counted.

The first current-source real-board release probe is complete on node 4/probe `001050272594`.
Shape `h384,se64,me192,m4,d2`, CMSIS tile 16/message batch 2 and deterministic capacity weights
link at 1,015,600 B Flash with only 208 B release headroom and 16,772 B whole static SRAM. Exact-
probe APPROTECT recover/program/verify succeeded; two clean BOOTs produced 49 isolated STEP and
10 MEM rows. P50/p95/max are `61.484/61.502/69.914 ms`, and the minimum reported stack free is
448 B. It is therefore a valid near-Flash boot/run capacity point but not a 20 ms candidate, a
trained-quality result or the final continuous-role model.

The bounded raw-schedule bracket was fixed before board results. It uses node 4, the same
CMSIS tile-16/message-batch-2 kernel, no neighbors and four seed-`20260810` multi-axis shapes near
320k parameters: `h160,se192,me16,m12,d3`, `h96,se32,me320,m24,d3`,
`h96,se320,me192,m12,d2`, and `h128,se96,me128,m16,d4`. Their analytical no-neighbor/full-mailbox
MAC pairs are respectively `318236/321308`, `207448/875608`, `278620/518236`, and
`300048/413712`. Each point requires at least 16 STEP and two MEM rows, no reset/fault, and at least
256 B free in every reported stack. The isolated raw-inference screen passes only when p95 latency
is below 20 ms. This is deliberately not an end-to-end radio, energy, trained-quality or maximum-
Flash claim. Isolated results are now closed: A=`20.715 ms` p95 (FAIL), B=`13.705 ms` (PASS),
C=`18.271 ms` (PASS), and D=`19.446 ms` (PASS). D is the largest tested isolated passing point at
320,359 parameters, but this four-point bracket is not a proof of the global maximum.

Before changing those shapes, the same four images received one current-fleet mailbox-compute
profile. A five-board target has at most four other physical nodes, so the host injected four
distinct, valid, zero-valued `AR1 RX` payloads after BOOT and refreshes them faster than the four-
inference mailbox TTL. Only STEP rows with `neighbors=4` enter the primary latency summary; at
least 16 such rows and two MEM rows are required, with the same 20 ms p95 and 256 B stack-free
thresholds. A six-slot injection is retained only as a future-fleet stress diagnostic: its UART
telemetry/control plane can saturate for fast candidates and cannot fail the present five-node
gate. This isolates current-fleet mailbox model compute and parser/mailbox plumbing while holding
the physical board and firmware constant. It is not radio airtime, contention, topology, energy
or direct-wireless evidence. `AUTOROLE_INFERENCE_STRIDE=4` was used only to keep the UART parser
and telemetry from starving this measurement; per-call cycle timing is unchanged. All four
full-mailbox points fail the 20 ms gate: A/B/C/D p95 are respectively
`22.306/44.124/30.408/26.291 ms`, with minimum stack free `400/384/416/392 B`. This proves that
the no-neighbor winner is not the current-fleet schedule winner and that message-encoder shape is
a first-class latency axis. It does not include radio airtime or energy.

The next four-neighbor boundary bracket is frozen before build or board results. A least-squares
diagnostic over A--D gives `cycles ~= 638246 + 2.5024 * full_mailbox_MACs`; it is used only to place
three candidates around 20 ms, never as acceptance evidence. All keep message dimension 12,
CMSIS tile 16/batch 2 and reduce the repeatedly traversed message embedding to 8: E
`h104,se224,me8,m12,d4` has 235,087 parameters and 234,836 estimated full-mailbox MACs; F
`h120,se176,me8,m12,d4` has 255,151 and 254,884; G `h136,se224,me8,m12,d3` has 269,311 and
269,108. Use node 4 and one stride-4 image per shape; capture an empty-mailbox segment before
injecting exactly four neighbors into the same boot. Each segment independently needs 16 exact-
neighbor STEP rows, two MEM rows, p95 below 20 ms and minimum stack free at least 256 B. Stop after
this three-point bracket: it is a local boundary experiment, not a quality or global NAS result.

That bracket is now complete. E/F/G all pass both phases. Their empty/full p95 latency is
`15.3866/15.9260`, `16.6224/16.7295`, and `17.5610/17.6753 ms`; minimum stack free is respectively
`432/400`, `432/432`, and `432/416 B`. G is the largest sampled joint pass at 269,311 parameters,
300,804 B Flash and 14,936 B linked static SRAM. Because the largest predeclared point still has
2.325 ms full-mailbox headroom, this run does not locate a failure boundary or global optimum. The
next systems step is one newly frozen upward bracket from G, still screening empty and exact-four
mailbox phases before any candidate can enter quality/NAS comparison. Do not reuse the earlier
single-axis 320k result as a joint pass.

That upward bracket is now frozen before builds or board reads. H=`h152,se192,me8,m12,d3`,
I=`h152,se224,me8,m12,d3`, and J=`h176,se144,me8,m12,d3` contain respectively
291,007/314,303/331,231 parameters and 290,788/314,020/330,988 analytical full-mailbox MACs. An
E/F/G-only placement regression predicts about 18.68/19.85/20.70 ms, but this prediction is not
acceptance evidence. Use the same node 4, same-BOOT empty→exact-four profiler, 16 STEP/two MEM
minimums, strict p95<20 ms and stack>=256 B. Stop after these three points and preserve every
negative result; do not tune a fourth point from partial outcomes.

The upward bracket is now complete and the frozen stop rule has fired. H passes both phases at
`18.9141/19.0259 ms` empty/full p95 with 432 B minimum stack free. I is the first sampled failure
at `20.3974/20.9656 ms`, despite 448 B minimum stack free; J also fails at
`21.4009/21.9789 ms` with 400 B minimum stack free. H links at 322,500 B Flash and 15,000 B whole
static SRAM; I/J link at 345,796/362,724 B and 15,064/15,128 B. Thus the local sampled joint
boundary is H-pass/I-fail, driven by latency rather than Flash or stack. Do not add a fourth point
or call H a global optimum. The next systems/model step is to carry the retained G/H runtime points
into a separately frozen trained-quality/QAT comparison with resource and integer-parity evidence;
the capacity images use deterministic untrained weights and provide no quality claim by themselves.

The next bounded experiment is frozen as a current-source runtime-to-QAT screen before training.
It uses only `indoor_fire_pm_fold_0`, seed 7, `external_event_validation`, the corrected float
teacher/student/AutoRole stages at four epochs each, and QAT-Q7 with a 24-epoch upper bound and
validation-only `best_val` checkpoint selection. The three fixed candidates are compact
`h16,se16,me16,m8,d2`, G `h136,se224,me8,m12,d3`, and H `h152,se192,me8,m12,d3`; upstream stages
use explicit `final` checkpoints. Compact must reproduce at validation AUPRC at least 0.95 or the
screen is invalid. G advances to exact QAT-checkpoint export/resource parity only if it beats
compact validation AUPRC; H advances only if it beats G. Stop after this one seed, do not tune
learning rates/epochs/shapes from the result, and do not call any passing point statistically stable
or globally Pareto-optimal. Test metrics may be emitted by the existing exploratory evaluator but
are excluded from every decision; this dataset namespace was already opened by earlier work.

That screen is complete. Compact reproduces validation AUPRC `0.982646`; G reaches `0.998869` and
therefore advances, while H reaches `0.998085` and stops because it is lower-quality as well as
larger/slower than G in this one-seed screen. G's float AutoRole/QAT gap is `0.001083`; its selected
QAT epoch is 7 and exact checkpoint SHA-256 is `8b762c40...4de5`. The first exact export exposed an
invalid parity stimulus: the old arithmetic generated 128 for message dimension 12 and relied on
NumPy's former implicit int8 overflow. The parity generator now performs explicit two's-complement
wrapping, and a 12-dimensional trained-export plus Python/C++ golden regression passes. Regenerate
G's resource artifact from the clean fixed source before accepting any resource join.

The clean exact G build then exposed a second artifact-binding gap before any timing was accepted:
capacity firmware compiled `AUTOROLE_NODE_ID=0`, while the selected physical board is inventory
node 4. The profiler rejected the first BOOT instead of relabelling it. Capacity builds now accept
an explicit uint16 firmware node ID, include it in the report and artifact-identity schedule, pass
it to CMake, and require a runtime board join to match it. Rebuild the exact G artifact with
`--node-id 4`; only that image may be flashed for the quality-bound runtime profile.

The rebuilt node-4 artifact closes that one-seed loop. It binds QAT checkpoint `8b762c40...4de5`
to artifact identity `c5b0abad...8611`, 268,863 exported parameters, 300,416 B Flash, 14,932 B
whole static SRAM and 1,052 B planned inference scratch. OpenOCD programmed and verified firmware
SHA `1bd742d8...af5a` on probe `001050272594`. One same-BOOT trace passes empty/full phases at
`17.9736/18.0699 ms` p95 with 432 B minimum stack free; raw SHA is `0b731abd...e858`, and an
independent parser reproduces all counts, p95 values and stack minima. This is the first current
candidate with one continuous lineage from float training through QAT/int8/resource build to a
real four-neighbor board run. Both bounded follow-up runs are complete: fold/seed 0/7, 1/13 and
2/23 give QAT validation AUPRC
`0.99886894`, `0.99588843` and `0.99996767`; their mean float-to-QAT gap is `0.00171388`, so both
pre-registered conjuncts pass. The validation median is fold-0/seed-7, which is already the exact
node-4 artifact;
therefore no further build or board run is authorized. The existing profiling command also emits
test diagnostics by schema. Those values were automatically produced but are excluded from every
threshold, ranking and action. The full-mailbox evidence still excludes radio airtime and energy.

The completed gate bypassed the previously generated all-subject processed artifact. A phase-gated ZIP
reader opens only S1/S2 for design/prepare and only S1/S2/S3 for the one allowed execute; S4 is not
in either member allowlist. The S1/S2 train artifact is frozen: pending contract
`f93727bb...e0471`, weights artifact `0c5ab6ef...7770`, manifest file `9b756f23...1fda`, and final
execute contract `9801b465...50bc`. It contains 7,175 run-safe windows and 251,125 local/K2 rows.
The first reference prepare timed out at the declared one-hour limit; an exact differential feature
cache reduced the successful captured run to about 30 seconds without changing any row. Before the
single S3 opening, the code and bindings were committed and pushed and the focused/full suites and
independent read-only audits passed. The one execution from clean commit `efdbee8` is PASS: the
target-aware oracle improves the best train-frozen arm by `17.6371%`, wins `30/30` correlated
run-target coverage cells, changes pair on `9696/16885` adjacent eligible windows, and exceeds the
256-shift diagnostic p95 by `24.9366` percentage points. This permits only one local-observation
selector feasibility gate. The 30 cells are not independent repetitions and the circular shifts
are not a p-value. Freeze the downstream protocol without using S4; do not rerun or retune this
upper-bound gate.

Convert the completed data, CTDE, quantization and five-board plumbing into defensible comparative
evidence. The immediate work is a measured-energy training loop, a real/virtual/hybrid topology
curriculum, graph-lifetime peak-SRAM planning, true conditional execution and board-measured
operator/resource Pareto profiling.

The reconstruction simulator now uses the six-slot deployment mailbox rather than the four-neighbor
graph construction limit. Action-Q and straight-through credit both failed their predeclared exact-
intervention ranking gates. The follow-up graph-4/mailbox-6 dynamicity ablation also rejects the
current complex CTDE interpretation: the selected actor Pareto-improves its warm start, but a
train-only static duty-rate control slightly improves both RMSE and energy over full dynamic, while
the node-permuted comparison wins only 5/8 paired episodes. Retain the fixed-rate policy as the
current task baseline; do not spend more seeds, epochs, coefficients or credit variants on this UCI
PS1 objective. The validation-only Intel rotating-outage information probe is now closed as a mixed
negative: the exhaustive target-informed oracle beats the train-static priority by 12.92% RMSE in
all three blocks, but static neighbor reporting beats local hold by only 0.78% versus the frozen 5%
entry gate. Do not implement a causal selector or CTDE from this result. Advance to the pre-ranked
Indoor Fire joint virtual-propagation task, keeping synthetic graph/event provenance explicit.

The Indoor Fire entry contract is now frozen before execution. It uses only PM channels 0/1 from
`indoor_fire_pm_fold_0`, preserves the source scenario groups and train/validation/test split, and
generates sixteen seeded causal views whose communication edges also define synthetic propagation
delay. A train-fitted previous-local baseline is compared with previous local plus incoming-neighbor
history on validation only. Every channel must reduce aggregate RMSE by at least 10% and improve at
least 80% of eligible nodes. Failure stops the route without threshold/topology tuning; success
allows exactly one bounded CTDE seed. The dry-run estimates 8,107,264 B for dense `x+mask` and is
write-free. This is an exploratory task-information gate, never physical Indoor Fire geometry.

That reconstruction-plumbing gate passed, but both channels improved by approximately 99.99%
because the synthetic generator deliberately aligns an upstream neighbor's previous value with the
downstream target. Do not interpret its frozen `on_pass` action broadly and do not launch PPO from
that result. The immediate decision gate is now a seeded-spatial localization upper bound on the
original nine Indoor Fire PM streams: train chooses one exhaustive static 3-of-9 reporter subset;
validation compares it with a target-aware dynamic oracle over the identical 84 subsets and exact
reporter budget. Passing requires at least 10% RMSE gain, wins in at least three of exactly four
positive validation groups and at least 20% within-group subset changes. A pass permits only one
train-fitted local-observation selector feasibility gate; failure stops without tuning seed, K,
sigma or thresholds. Test remains unopened throughout.

The seeded-spatial gate is now closed as a mixed negative. At identical 3-of-9 budget, the
target-aware oracle improves validation localization RMSE by 21.69% and wins all four positive
groups, but its reporter subset changes on only 70/670 eligible within-group transitions (10.45%),
below the frozen 20% dynamicity threshold. Do not train the local selector or CTDE and do not tune
the spatial construction.

The already-ranked LWSNDR route is now rejected at dataset suitability rather than promoted to a
formal experiment. Current chronological validation/test have no positive event. Within singlehop,
node 1 alone spans the sole global event (`2343..2459`); within multihop, node 3 alone spans its
sole global event (`2423..2522`). Thus validation-best static K=1 already has exact onset/recovery
label support, while the four node files are observations of the same event rather than independent
groups. Record `reject_lwsndr_dynamic_role_suitability_nested_event_support`; retain the data only
for static reporter/message plumbing or singlehop-to-multihop transfer sanity. The active software
gate moves to reset-safe MetroPT-3 causal views and must prevent current-value identity copying,
use an exact reporter budget, keep test unopened and treat a target-aware oracle only as an upper
bound before any local selector or CTDE work.

That MetroPT gate has now completed from clean commit `94aa12c` and is RED. The shared model uses
fit-only windows from the first 27 train segments; the static pair is ranked on the remaining nine;
all 64 validation windows use the same weights and exact K=2 budget. Static improves the local-lag
baseline by only `0.00001791` relative macro RMSE, while the target-aware oracle improves static by
`0.000000968`. It wins zero of four phases; its 11/59 within-segment changes equal 18.64%, below
20%, although it uses four distinct subsets. Stop without changing lag, K, window, ridge, phase or
threshold and do not implement the local selector/CTDE.

The representation defect is now closed as future-facing data engineering, not a post-hoc rescue.
`metropt3_apu_semantics_q7_v1` name-maps the official seven analogue and eight binary channels,
fits analogue p99.9/Q7-aware denominators on February only, and encodes binary 0/1 as exact Q0.7
`-64/+64`; missing remains numeric zero with mask zero. The official transform, source PDF/archive,
train split, full shape, semantic order and metadata are externally pinned and reject mutation,
resealing and profile downgrade. The legacy artifact and RED result remain immutable. The active
software decision is now to rank at most three new persistent-fault/state-dependent task routes and
freeze one minimal validation-only information gate before any selector, CTDE or training budget.

That route ranking is now complete. KAIST persistent target-sensor-observation dropout ranks first;
Indoor Fire persistent reporting remains second with weaker four-group evidence, and a controlled
five-node switched-reliability task remains third as mechanism-only synthetic evidence. The frozen
KAIST v1 gate uses all four synchronous native measurement points, exact K=2 among the three live
reporters, 0 Nm complete-file training, 2 Nm validation and unopened 4 Nm test. A shared decoder,
five-fold out-of-file utility, target-conditional static pair and allowed-local-history bidder are
compared under equal logical forward/scalar/common-control counts. Reporter features remain float
in this information gate; only bids are simulated Q7 and a pass first requires integer bidder
parity before one CTDE seed. Formal execution is permitted only from the independently reviewed,
hash-bound contract; direct in-memory results are explicitly unbound and cannot issue decisions.

The single official KAIST execution is now RED and independently verified as a valid negative.
Static K=2 worsens fixed-history local RMSE by 1.887%; local-bid improves that weak static arm by
only 0.800% and remains 1.072% worse than local. Although it changes pairs on 1468/1920 steps and
wins 10/15 files, the noncausal state shuffle retains 98.85% of the small routing gain, so allowed
local state does not explain it. The target-aware diagnostic oracle is only 4.28% better than
static and cannot rescue the gate. Do not run Q7 parity, CTDE, another seed or any K/burst/history/
threshold change. The active software decision moves to one controlled five-node switched-
reliability mechanism benchmark with a strong causal EWMA selector; it must remain synthetic and
will decide whether the bidder mechanism deserves repair before returning to Indoor Fire.

That synthetic benchmark is now frozen before opening formal validation IDs `64..79`. Training
uses IDs `0..31`; the implementation-invalid design spike is isolated at `32..47`; reserved test
IDs `80..95` reject under every split alias before offset or RNG generation. Per-target offset
assignment makes hidden-good occupancy exactly balanced on train while retaining prior-ACK causal
observability (single ACK AUROC `0.61414`, EWMA AUROC `0.79476`). Static-over-local is diagnostic,
not a gate. Formal checks compare hidden oracle, causal EWMA and a train-privileged-teacher/local-
input bidder against the best local/static/round-robin reference, plus episode wins, eight-step
post-switch task gain, state shuffle and clock controls. Selection and delivery traces have
separate hashes. Routed arms share the communication opportunity budget and a compute ceiling, not
equal actual selector compute; local is explicitly a lower-budget information reference.

The single formal switched-reliability execution is now complete and RED. Train-static is the best
local/static/round-robin reference at RMSE `0.505761`. Hidden oracle, causal EWMA and learned reach
`0.450691/0.481803/0.481261`, or gains `10.89%/4.74%/4.84%`, below their frozen
`15%/10%/8%` gates. Learned wins `10/16`; EWMA/learned first-eight-step switch-window gains are
only `0.42%/-0.06%`. Shuffle turns learned's positive gain into `-5.85%`, so its signed retention
is `-1.207` and the attribution check passes, but this cannot rescue the failed generator-headroom
and performance gates. The valid frozen decision is
`stop_synthetic_route_and_diagnose_generator_or_bidder`; because hidden oracle itself fails, do not
attribute the result solely to the bidder. Never rerun or tune v1 and do not launch its Q7/Indoor-
Fire pass continuation. The active software decision returns to route selection for a new contract.

The earlier node-0 fixture established the SB40-open, P22 SoC-only Source Meter path:
SW6=`DEFAULT`, SW9=`VDD`,
SW10=`OFF`, SW8=`ON`, J2 permanently powers the interface MCU/J-Link, and PPK2 VOUT/GND supply
P22 `VDD_nRF`/DK ground. All five probes and the PPK2 enumerate after the latest J2 reconnect.
The user's `dialout` group change is present in `/etc/group`; a fresh login will make it available
to ordinary processes. The already-audited privileged wrapper closed the pending concurrent test:
a 24 s PPK window was valid while the exact onboard probe opened and reported 3.300 V target
reference, but SWD still failed before DPIDR. PPK output is currently off.

Two user-performed J2 interface-domain power cycles plus the post-`dialout` bounded retest have now
completed the diagnostic. The first
cycle restored one SWD attach, program and verify, but a second attach failed after reset. The
second cycle was tested without rewriting Flash: a PPK-powered cold start produced no node-0
BOOT/STEP/TX telemetry, and the exact onboard probe again reported `VTarget = 3.300 V` but failed
before reading the SWD DPIDR (`cannot read IDR`). The 2026-08-09 retest reproduces that exact
boundary with 2,400,000 valid samples. No additional switch, P22 or J2 manipulation is requested.
The external-probe route is no longer active. Continue with the onboard J-Link path; if node 0
remains non-repeatable, move the one-shot measurement image to another already-known-good DK while
keeping the same P22/PPK2 measurement contract.

This closes SoC-only source/current capture and one onboard-J-Link program/verify in the fixed
wiring. It does not close repeated power-cycle/reflash automation. After the successful write,
later target-power cycles leave both SWD and node-0 UART inaccessible even though the PPK2 sees a
stable powered-current regime near 0.84 mA. Current alone cannot prove firmware semantics, so the
failure is conservatively classified as an unresolved target/interface power-domain reconnect
defect. USB reset, VCOM/DTR/RTS toggling, connect-under-reset, 3.0/3.3 V controls and physical J2
cycles have not made it repeatable. OTA remains a separately budgeted future Dongle path, not a
prerequisite for current measurement.

Repeated automatic reflash is no longer a prerequisite for the measurement loop. The bounded
policy is: node 3 is now the known-good measurement DK; the next hardware write is the already-built
hash-bound marker image to that exact probe, followed by D1--D4 trajectory capture. It must be
announced before execution. If automatic programming is not repeatable, request one human flash
while the agent verifies the exact image/hash and automates subsequent PPK2 capture. Do not spend
further budget trying to force unattended reflashing on the diagnosed node-0 fixture.

That one privileged read-only attempt is now exhausted. The replacement measurement target is node
3, probe `001050299869`; the user opened SB40 on that DK. Because no multimeter is available, the
isolation check uses a staged operational contract rather than a resistance claim: PPK output-off
control, bounded 3.3 V/20 mA preflight, then a 3.0 V concurrent PPK2/UART/SWD window. The final
window captured 1,000,000 contiguous samples, booted the expected `continuous_q7_v2` firmware over
UART and read DPIDR `0x2ba01477` through the onboard J-Link. PPK2 was shut down afterward. This is
sufficient fixture evidence for the present experiments, but it does not measure the physical
resistance of the SB40 cut or prove calibrated absolute current.

The hash-bound `operator_batch_v1` marker image was built and written to node 3 after the exact
probe first exposed APPROTECT. A bounded recover, program, verify and reset completed successfully;
the HEX SHA-256 is `d4ad96286c10e85277339c1781408302a1e78c31b7736ca4c5dbfaf72553c5c0`.
The subsequent 5.5-second marker preflight rejected the digital evidence: all `600064` D0 samples
were high, D1--D7 were low and the required four-pulse D7 preamble was absent. The firmware is not
proven absent merely because OpenOCD reported `Verified OK`; that verifies the image bytes, not
GPIO execution or the host-side digital interpretation. PPK2 is off and the invalid raw
trace was deleted after hashing (`d657432eeb423c9c36bbd8989b6e1b652a51dd9316de2fa553862e7c5347f858`).
The user has since reconfirmed node-3 D0--D7 are already wired against Arduino D2--D9/P1.03,
P1.04, P1.05, P1.06, P1.07, P1.08, P1.10 and P1.11, with common logic ground and a 3.0 V logic
reference. The previous wiring-mismatch diagnosis is therefore withdrawn. No human, P22, J2,
switch or SB40 action is requested; inspect the marker GPIO configuration, board pin mapping,
PPK2 channel numbering/threshold and capture decoder before deliberately scheduling another short
preflight.

The future 20--30-node path now has a schema-v2 host contract: every target binds a freshly hashed
rollback image, and a deterministic simulator exercises canary/bounded batches, pre-confirmation
rollback, partial-confirmation quarantine and future-batch halt. A transport-independent execution
controller now adds full pre-rollout and per-batch runtime attestation, conservative partial-write
rollback and hash-bound hardware authority. It still has no real adapter or execution CLI, and the
planner remains `ready_to_execute_real_update=false`; the next OTA gate is a real transport adapter,
production signing and hardware interruption/recovery tests.

The deployable-profile join now revalidates calibrated energy and board runtime even for direct API
callers. Runtime BOOT/STEP/MEM telemetry is parsed from the hash-bound raw JSONL to derive step
count, neighbor histogram, latency and stack high-water, then matched to the exact artifact graph,
kernel/tile/batch and schedule. Provisional values cannot enter measured Pareto axes, and linked
static SRAM is not added to planner arena/scratch or runtime stack high-water. Deployable Pareto
selection also reloads the QAT evaluation, manifest and checkpoint evidence, recomputes mean
validation AUPRC and revalidates the quality/resource shape and deployment contract. Evidence rows
cannot downgrade to an unbound mathematical Pareto by deleting provenance, and measured axes require
the resource firmware's QAT checkpoint SHA to occur in the matching quality evidence.

## Current Evidence

- Five stable SEGGER serials map to node 0--4. On 2026-07-31 all five were rebuilt and flashed with
  the same trained `continuous_q7_v2` model, CMSIS-NN output tile 64, message batch 1, 64 MHz
  inference timing and one-second identity patterns `12`, `13`, `14`, `23`, `24`.
- The uniform image uses 35,456 B Flash and 14,156 B static SRAM, including 3,799 exported int8
  parameter bytes and 436 B reported model workspace. A fresh strict smoke passed line, star,
  ring, mesh, seeded random-connected, total-loss and delayed disconnect/recovery scenarios; every
  scenario cleared all five mailboxes and observed STEP/TX from every node.
- Float/QAT/export/C++ arithmetic is closed by a Python integer reference and compiled production
  golden tests. A recurrent-evaluation audit found that the earlier capped classifier protocol
  sampled isolated, class-balanced timestamps and reset recurrent state at every gap. All 88
  retained evaluations now use `causal_recurrent_evaluation_v2`: one contiguous causal window,
  reset only at a real sequence boundary, with checkpoint/evaluation hashes bound in the manifest.
  A later audit found that the deployment-entry config leaked QAT into pre-QAT actor stages; the
  former `0.93721/0.95506` result is invalid. A matched three-fold by three-seed, four-shape screen
  now treats upstream checkpoint policy as an architecture-dependent validation choice. Under the
  common 24-epoch QAT cap, the retained compact/deep-4/wide validation AUPRC points are
  `0.98648 +/- 0.01214`, `0.99291 +/- 0.01118` and `0.99783 +/- 0.00211`. Their exact
  CMSIS tile-16/message-batch-2 builds use 3,799/99,255/99,799 parameters,
  35,236/130,788/131,268 B Flash, 14,092/14,412/14,540 B static SRAM and
  340/628/692 B modeled workspace. Test is excluded from selection. A targeted 48-epoch extension
  only for three cap-hitting runs changes wide to `0.99805 +/- 0.00157` and leaves the Pareto
  membership unchanged; this is sensitivity evidence, not a new common budget.
- A same-board, same-model, four-neighbor A/B measured CMSIS message batch 2 at a 33,378.5-cycle
  median versus 35,358.5 for batch 1 on the 64 MHz timing source: about 30.94 us or 5.60% lower.
  Interrupt-tail variance remains, and no energy conclusion is made before PPK2 capture.
- Indoor Fire, Industrial Fire, UCI Hydraulic and KAIST vibration adapters now preserve provenance,
  split boundaries and virtual-topology assumptions. KAIST is 93.33% positive per load split;
  balanced evaluation gives teacher/student test AUPRC 0.807/0.623, while the 24-run replay-PPO gate
  screen remains near random and does not validate learned role semantics.
- MetroPT-3 adds 1,516,948 one-APU, 15-channel steps without pretending channels are agents. Its
  memory-bounded online eight-view path reduces dense full-series `x+mask` from an estimated
  1,456,270,080 B to 61,440 B per 64-step window and preserves 36 February reset-safe segments.
  The source NPZ still remains resident. A one-seed, three-epoch online-window smoke reduced joint
  reconstruction/forecast/aggregation/event loss from 1.4961 to 1.0325; this proves trainability of
  the bounded interface, not source streaming, convergence or held-out quality.
- PPK2 `D9BCD57B39C3` completed five independent 15,350,048-sample role captures. Mean sleep power
  is 12.850 uW at 3.0 V (CV 2.17%). Mean per-run median idle-subtracted INT8 inference energy is
  6.472/6.485/7.644/6.497 uJ for sentinel/scout/relay/reporter; their CVs are 0.45/0.54/0.11/0.46%.
  Factory metadata says `Calibrated=0`, so the result remains provisional. Nordic official-App
  export is one optional parser cross-check, not a capture prerequisite; a hash-bound known-load
  validation is the preferred independent conversion check. Five derived summaries remain; three
  raw cycles are retained and two have hash-matched deletion tombstones under the explicit
  retention policy.
- A post-`dialout` P22/SWD diagnostic captured 2,400,000 contiguous samples over 24 s at 3.0 V
  with zero gaps, invalid ranges or saturation. Powered mean/median/p95/p99 current was
  846.93/863.61/950.67/975.63 uA. The exact probe still failed before DPIDR; this confirms
  simultaneous target-current capture and onboard-interface operation but not repeatable debug or
  firmware execution. Its raw hash is recorded in progress and the disposable trace was removed.
- The provisional energy profile is schema v2. It retains the measured compute term and explicit
  sensing/communication/message proxies, adds received-message/payload, role-update/switch and
  recovery events, and fixes normalization at 6.764587503629001 uJ. Unmeasured event weights are
  zero and marked `unmeasured_disabled`; no coefficient was invented. A real replay-PPO smoke
  propagated the contract end to end and reported 4.241234 uJ/node-step with component breakdown.
- A five-seed measured-compute penalty probe completed for direct and latent-d2 RMAPPO at
  coefficients 0, 0.05, 0.15, 0.5 and 1.0. Direct gates reduce mean realized energy by 7.21% at
  coefficient 1.0 without a mean AUPRC loss in this short replay probe; latent-d2 changes only
  0.22%, and shuffled latent remains nearly neutral. This isolates weak latent credit/decoder
  semantics rather than just a too-small penalty scale; it is exploratory, not final convergence.
- A split-independent Intel event task now uses 65,536 steps, 54 registered-coordinate nodes and
  four channels. Its 216 coordinate-derived policy edges are bounded by receiver indegree and are
  explicitly not called radio-link traces. The four-epoch decentralized warm start reaches
  validation/test AUPRC 0.5800/0.2468; the seeded label and short budget keep it exploratory.
- A replay-evaluation audit invalidated the original 12-update selection: its reported AUPRC
  silently discarded nodes whose task gate was off, so 0.580/0.457 were selective-only scores at
  roughly 30%/42% coverage. The corrected system metric uses the environment's actual zero output
  for an inactive task while retaining selective and coverage-adjusted diagnostics. Under the same
  three seeds, direct/latent-d2 system AUPRC is `0.2493 +/- 0.0120` / `0.2481 +/- 0.0206` at
  4.326/3.133 uJ. The former locked-test report is not valid system-selection evidence and test is
  not reopened.
- A reusable processed-split audit now defaults to train/validation and opens test only on an
  explicit request. On the Intel event artifact, validation missingness is 5.64 percentage points
  above train and temperature/humidity/voltage means move by 0.84/0.99/1.41 train standard
  deviations, while injected-event prevalence changes by only 0.44 percentage points. This
  isolates chronological background/missingness drift as the next train-side diagnosis; the
  locked test remains unopened during follow-up selection.
- A provenance-driven event-invariance probe then rejected temporal centering for this task.
  Temperature is the recorded injected channel; its strictly local current-value AUPRC is
  0.275/0.288 on full train/validation, whereas every causal EMA, last-delta and one-hop residual
  candidate is worse. Validation ranking therefore does not reproduce the locked-test collapse.
  The next diagnosis is validation episode/topology sampling variance, still without consulting
  test.
- Three paired 64-episode validation blocks reduce schedule noise enough to change the practical
  ranking: representative direct/latent system AUPRC is `0.2374 +/- 0.0084` /
  `0.2073 +/- 0.0067`, while the schedule-matched strictly local temperature score reaches
  `0.2803 +/- 0.0133`. This short gate-only PPO is therefore not retained as a task-quality winner;
  a 48-update follow-up also remains below the raw causal-neighbor bound and closes further
  gate-only budget expansion on this task.
- A deterministic rotating signal-holdout contract now measures whether a task actually rewards
  neighbor content. On the Intel real graph, three content fine-tunes improve held-node AUPRC from
  the dense student `0.12741` to `0.14358 +/- 0.01973` with two of three seeds improving; the raw
  causal-neighbor bound is `0.20294`. On identical episode-hybrid schedules, however, the paired
  gain shrinks to `0.00302` (`0.08388 -> 0.08690`), so topology/domain alignment is now an explicit
  acceptance axis rather than an afterthought.
- IPPO had a causal credit defect: its local critic was trained with team-mean returns. IPPO now
  uses per-node reward/value GAE while RMAPPO retains team returns. A bounded three-seed rerun still
  reaches only `0.07999` direct and `0.07567` latent held AUPRC, below the paired dense student, so
  neither more IPPO budget nor the current latent decoder is retained for this Intel objective.
- The virtual-view builder had reversed the repository's source-to-destination edge contract. The
  corrected UCI/KAIST 16-view artifacts now give every node indegree 2--4 and have fingerprints
  `3191230d...` / `e746d575...`. UCI pressure has negative causal AP lift at both 25% and 50%
  holdout, so it is rejected for the current pump-leak label. KAIST RMS has +0.04681 AP lift but
  93.33% positives; it remains an imbalanced auxiliary stress test, not the main role-learning
  proof.
- A joint synthetic propagation/communication version of UCI PS1 now passes a train-only causal
  information gate: local-history RMSE `0.27439` falls to `0.000667` with incoming-neighbor history.
  A deployable task-head reconstruction then improves validation RMSE over forced local-only in all
  three seeds (`0.72370 +/- 0.03437` versus `0.99653 +/- 0.09492`). This admits the task as a
  synthetic neighbor-dependent curriculum entry; it does not make the graph physical.
- A matched 4-epoch, 4096-step/epoch, `2e-4` float/PTQ/QAT control measures full-message RMSE
  `0.42663/0.64822/0.51662`. QAT recovers 59.39% of PTQ loss in three of three seeds but retains a
  21.09% relative gap from float. Numeric profiling found 40.80% task-output boundary occupancy.
  A task-scale-2 Q7 contract then improves all three seeds and lowers mean RMSE to `0.46642`,
  leaving a 9.33% float gap. The median task-scaled endpoint passes export parity, production C++
  golden parity and a 256-step integer reconstruction replay at 0 LSB; task-output boundary
  occupancy falls to 1.86%. Its refreshed scalar/CMSIS exact Zephyr builds use 32,904/35,424 B
  Flash and 13,896/14,088 B static SRAM. The scalar image booted under PPK2 power, but calibrated
  phase-marked inference energy and matched kernel latency remain unmeasured.
- Equal-parameter host and linked-firmware probes reject a width-only interpretation of capacity.
  The final source/toolchain-bound edge uses shape `(320,16,128,m,3)`. Scalar `m=8` contains
  1,019,575 exported bytes and links at 1,048,496 B Flash with 15,888 B static SRAM and 1,876 B
  modeled workspace; `m=9` overflows. Direct-SMLAD `m=7` links at 1,048,128 B and `m=8` overflows.
  CMSIS tile-16 `m=2` contains 1,016,851 bytes and links at 1,048,244 B with 15,944 B static SRAM
  and 1,940 B workspace; `m=3` overflows. These are clean build-only physical-Flash observations
  with zero release margin, not boot/run, quality, stability or energy evidence.
- A current-source 32 KiB release-margin screen covers 12 near-985k multi-axis shapes with depths
  2--4. Every scalar/direct point fits; the largest-parameter sampled point has 985,511 parameters
  and links at 1,014,540/1,014,608 B. CMSIS tile-16/message-batch-2 has more code/scratch overhead:
  a sampled 984,095-parameter shape fits at 1,015,564 B, while a 984,263-parameter shape is four
  bytes over the 1,015,808 B release budget. These are compile/release brackets, not boot/run or
  global-optimum claims.
- The repeated-batch power image now brackets D1--D4 operators and supports 256 repetitions. For
  the same 99,895-parameter deep-3 cell, scalar/direct/CMSIS-tile-4 builds use 128,824/128,912/
  131,312 B Flash. Scalar and direct use 14,412 B static SRAM and 572 B workspace; CMSIS tiles
  4/8/16/32/64/128 keep the activation arena at 572 B but raise total workspace from 588 to
  1,084 B. Tile 4 is only the static-resource minimum; board energy/latency selection is pending
  the reflash blocker.
- A strict host-only fleet planner produces canary-first batches of 1/2/2 for five nodes and
  1/5/5/5/5/5/4 for thirty. It validates hardware UID, probe, current image, artifact hash,
  transport and rollback metadata and always reports `ready_to_execute=false`. The new generic
  controller executes the same state contract only through an injected, fully attesting adapter;
  fake/replay coverage passes, but no real adapter, production signing or hardware rollback proof
  exists yet.
- The real UCI validation replay now emits a tracked 256-step node-0 continuous-role artifact.
  The fixed little-endian stream is 31,232 B, binds checkpoint/data/header/topology hashes, contains
  108 distinct 5D latent/action vectors and 205 changed-action transitions, and has binary SHA-256
  `10cf33a12340848fa64b9753888357c817a2f4b7cec20864bf2fd9bb997b4988` plus expected-output
  CRC32 `d93334c1`. QAT/integer parity, deterministic regeneration and bit-flip rejection pass. Its
  state is `Host-verified`, not `Firmware-digest-verified`.
- A matched three-seed continuous-role CTDE energy diagnostic now charges normalized realized
  actions. With the same provisional schema-v2 profile and 64-update budget, coefficient `0.15`
  reduces mean normalized action energy from `0.48678` to `0.37135` while mean task return changes
  from `0.77040` to `0.77823`. Both coefficient arms fail the predeclared all-seeds-above-fixed-half
  smoke gate, so this is evidence that the energy term changes policy direction, not convergence.

## Active Work

1. Close the current UCI PS1 complex-credit route. Under the corrected graph-4/mailbox-6 contract,
   the selected actor improves warm RMSE/energy from `1.001998/0.586580` to
   `0.959543/0.426375`, but the train-only fixed-rate control reaches
   `0.958798/0.423200`; it matches/dominates full dynamic and full wins only 4/8 episodes. The
   node-permuted control is energy-matched within 0.21% and full dynamic improves aggregate RMSE by
   1.34%, but wins only 5/8 instead of the frozen 6/8 requirement. The immutable result SHA-256 is
   `3786d8b99464459bd905ed5505aba74755d78fa7eed0bbf953ff1bb4828612ae` and an exact deterministic
   rerun reproduced it. Retain fixed-rate duty calibration as the baseline and do not expand this
   task to more seeds, credit models or scheduler temperatures. Dynamic continuous roles remain an
   interface and research goal, but require a later task with demonstrated state-dependent value.
2. The node-3 marker path is now end-to-end verified. During one bounded capture the exact onboard
   probe recovered/programmed/verified firmware `d4ad9628...c5c0`, after which PPK2 observed the
   D7 preamble and complete 150 s five-role gate with no counter gap, invalid range or saturation.
   The valid raw SHA is `862416e8...fc91`; its hash-matched analysis and deletion tombstone remain
   after pruning the 64.4 MB raw. PPK2 is off and there is no wiring action for the user.
   The resulting node-3 energy profile is deliberately provisional: `Calibrated=0`, one power
   cycle, marker profiling firmware rather than trained G, and no radio airtime. Its weights may be
   used only with `allow_provisional` for reward-shaping smoke/sensitivity. Do not promote them to
   the measured Pareto axis or an absolute energy claim. The next hardware-quality gate is either
   an official-app/known-load calibration cross-check or a separately frozen exact-G power run;
   neither blocks software training or simulator work. The exact-G marker image is now build- and
   lineage-bound (HEX `4722824a...982d`, CMSIS tile-16/batch-2) but has not been flashed; any capture
   must first freeze that one image, node 3, one service reflash and provisional-only acceptance.
   That single-cycle contract and its fail-safe executor are now frozen in
   `configs/experiments/g_qat_operator_energy_v1.yaml`: live preflight binds all five probes,
   node 3, PPK2 and the exact image; an OpenOCD-failure drill terminates capture and issues a
   second output-off. Execute it only once from a clean commit, then analyze/prune by hash.
   The one execution is complete. Use only the complete sentinel/scout/relay operator batches;
   reporter inference was boundary-clipped by the 160 s window and is explicitly rejected. The
   resulting exact-G provisional profile supersedes the small-marker compute coefficient for new
   reward smokes, while both profiles remain non-paper and factory-uncalibrated.
3. Retain standard train-only z-score for the existing continuous-sensor artifacts, except for the
   externally pinned MetroPT semantic-v1 analogue/binary profile. Keep explicit float
   teacher/student/AutoRole stages and QAT `best_val` under a 24-epoch upper bound as the common Q7
   protocol. Keep final upstream parents as
   the conservative pipeline default; select upstream `best_val` explicitly per architecture from
   downstream QAT validation, never test. The generic all-channel p99.9 robust-symmetric
   normalization and deep-3 shape are rejected on current evidence; MetroPT's name-scoped analogue
   transform is a separate data-semantics contract, not a reversal. Retain compact, deep-4 and wide as distinct resource-quality
   Pareto points rather than naming one global optimum. Continue the staged dataset/task
   curriculum: masked reconstruction and prediction, graph/missing-information recovery, event
   detection/localization, then CTDE role-resource control, with source-safe physical,
   seeded-virtual and hybrid graph splits. Revisit learned clipping or per-layer affine QAT only
   when a retained architecture again shows a measured gap. Task-scale-2 v3 is the bounded repair
   for the current reconstruction gap; its remaining float delta is reported rather than used to
   justify an open-ended quantizer or epoch search.
4. The environment cost contract now covers local gates, forwarded hops, received messages and
   payload, role updates/switch magnitude and one-shot fault recovery, with fixed normalization and
   per-component reporting. Node-3 operator batches now provide provisional sensing, mailbox-aware
   communication, inference and full-message coefficients. A same-seed CUDA smoke lowers final
   normalized action energy from `0.70822` to `0.54183` when coefficient `0.2` is enabled, proving
   reward wiring/direction only. Keep the five event coefficients disabled until isolated event
   protocols exist, and do not double-count mailbox/message costs. Compare direct gates, continuous latent and legacy role on
   identical schedules. Stop widening both the coefficient and gate-only Intel budgets: latent-d2
   barely responds, corrected IPPO does not beat dense content, and 48-update RMAPPO does not close
   the causal-neighbor gap. The source-safe graph-propagation reconstruction entry gate now passes,
   so reconnect CTDE to this task with paired training/evaluation topology provenance and a
   local-only baseline before adding prediction/localization stages. Use task-scale-2 v3 as the
   reconstruction deployment candidate; do not widen the quantizer search unless a retained task
   still exposes a material validation gap. The frozen Intel task-information gate used exactly two
   non-outage reporters on three chronological blocks. It passes oracle-over-static (12.92%), all
   three block and schedule-change gates, but fails static-over-local (0.78% versus 5%). Per the
   frozen disposition, stop the Intel dynamic-role route and move to Indoor Fire graph-coupled event
   propagation/localization. The oracle remains an optimistic validation-target upper bound, not a
   decentralized policy. Retain true trigger-based actor/kernel skipping as the deployment objective.
5. Extend the implemented operator dependency graph and lifetime/alias/tile scratch analysis only
   when a retained temporal/conditional kernel needs it. Calibrate predicted activation peak
   separately against linked SRAM, RTOS/radio buffers, stack high-water and board p50/p95/p99
   latency.
6. Add MCU int8 kernels and board profiles only for operator families that survive host/task
   screening. Prioritize deep/narrow recurrent or causal temporal blocks, shared trunk plus truly
   skippable role-conditioned heads/adapters, and lifetime-aware buffer reuse.
7. Reserve explicit release Flash/stack/radio margin and repeat runtime boundary probes. Tiling
   bounds activation/accumulator SRAM; it does not enlarge physical Flash or require copying the
   full weight tensor into RAM.
   Treat OTA as a separate optional release profile: the default internal MCUboot layout halves the
   application slot, while BLE/mcumgr adds resident SRAM and idle/update energy. Keep SW6/J-Link as
   the development default unless an OTA prototype passes build, signed upload and recovery gates.
8. Keep the board-mounted J-Link as the development/measurement programming path. Treat the one-
   PPK/five-node mux fixture and USB DFU/Mesh OTA as later, separately measured expansions.
9. Keep `intel_replay_hybrid_selection.yaml` as the reproducible topology/energy reference. Its
   validation selection and one locked test are complete, with physical and policy graph hashes
   separate. The current Intel event objective has exhausted its bounded gate-only, local-credit
   and topology-pairing diagnostics; do not inspect test again or spend another PPO budget on it.
   Reuse its holdout and schedule contracts for the next task only after a validation-only raw
   neighbor probe beats prevalence and train/evaluation graph regimes are explicitly paired.
10. Keep external-provider and model-effort routing as a background ResearchOps task with an
   independent acceptance contract. The bounded v3 audit made zero calls because all four optional
   third-party credentials were absent; it is parked rather than promoted to a human blocker.
   Endpoint/authentication/schema/cache-observability failures must not become model-competence
   scores, and this work must not block AutoRole training, quantization, simulation or deployment
   evidence.

## Guardrails

- Do not claim direct-radio, power, energy, role causality, final model quality or simulator fidelity
  without captured evidence for that layer.
- Keep raw datasets and disposable outputs out of tracked source paths; retain only the smallest
  useful exploratory and hardware evidence locally.
- Retain all small manifests, per-run analyses and hashes. For provisional long traces, retain at
  most three raw replicates per series after a hash-matched aggregate exists; paper-eligible raw
  data must instead be retained or moved to an explicit external archive.
- Target about 500 lines per hand-written code file and require a responsibility split before 600.
- Keep only `main` plus the deliberate `esp32-archive-20260707` tag; do not create backup bundles or
  persistent integration branches for ordinary reversible work.
- Preserve human Git attribution and use @yuanhao-bai when referring to that contributor.
