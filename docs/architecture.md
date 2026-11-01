# Architecture

## Scope

AutoRole-Tiny targets homogeneous nRF52840 sensor nodes. Every node runs the same firmware and
model parameters. Node behavior may differ only because its local sensor input, mailbox, link
observations, resource state, and recurrent state differ.

The repository contains reusable implementation mechanisms and historical evidence. It does not
currently claim an admitted end-to-end autonomous-role result.

## Code and evidence boundaries

Reusable mechanisms live in `src/autorole/` and the corresponding host/firmware interfaces.
Retained task-specific runners in `scripts/data/` and `src/autorole/train/` support bounded
research or historical replay; their presence does not make a route current.

The Freiburg host pilot separates the causal decoder and sender state in
`models/freiburg_paid_context.py` from typed logical accounting in
`models/freiburg_paid_costs.py`. Independent fit, action, state and cost replays
live in `scripts/experiments/freiburg_paid_*_reference.py`. The frozen task configs,
active state and evidence index define qualification and consumed data boundaries.
`models/freiburg_task_value.py` adds the separately qualified source-local task-loss
controller; its cost ledger and independent fit/replay modules use the matching
`freiburg_task_value_*` names. Model, threshold and schedule selection precede assessment.

The processed METR-LA route uses `data/pems_hdf.py` for guarded numeric HDF
qualification and `models/local_forecast.py` for a shared local ridge/int8
baseline. `scripts/data/fit_metr_local_forecast.py` enforces partition-local
windows and retains training statistics, predictions and costs;
`scripts/data/replay_metr_local_forecast.py` separately reconstructs authorized
raw bytes, windows, model parameters and metrics. The fixed baseline protocol
is `configs/tasks/metr_local_forecast_v1.yaml`. It introduces no peer packets or
role mechanism; the active state and source register retain its consumed and
reserved ranges and its processed-signal limits.
`data/metr_peer.py` adds fixed logical 12-byte unicast transcripts, one-tick
arrival caches and legal own/clock/EMA/peer feature construction. Its task runner
is `scripts/data/evaluate_metr_paid_peer.py`; the separate
`scripts/data/replay_metr_paid_peer.py` reconstructs cache timing, bytes,
statistics, predictions, metrics and costs. Protocol 626 is a retained negative
continuous-sensing screen, with no role actor or physical-radio claim.
`data/metr_budget.py` applies explicit acquisition availability before history,
EMA, last-valid state and message construction. The paired factorial runner
`scripts/data/evaluate_metr_sensing_budget.py` reuses authenticated 626 inputs;
`scripts/data/replay_metr_sensing_budget.py` independently reconstructs the
observation masks, acquisition timing and all outputs. Its fixed 627 protocol
is retained negative evidence; raw truth and validity at inactive positions
remain evaluator-only, and cheap rule controls have separate cost accounting.
`data/metr_innovation.py` isolates the FIT-only structural diagnostic from those
predictors: its loader decompresses only two FIT members, and its causal sender
differences use the pre-acquisition cache. It retains joint and per-edge moments
for separate own-conditioned associations. `audit_metr_innovation.py` writes
the primary evidence; `replay_metr_innovation.py` derives values from a bounded
raw FIT prefix and independently rebuilds state, features and statistics.
This diagnostic supplies a route decision, not a deployed prediction model.
`data/inference_compute.py` supplies a separate source-free host cost instrument.
It times four phases of the existing batched NumPy frontend/reference-head path
on fixed synthetic buffers; dataset arrays and trained parameters are not loaded.
The audit runner retains raw CPU/wall samples and counter-overhead sensitivity;
its replay rebuilds each synthetic window, integer outputs and timing summaries.
These measurements concern the reference API path, not sensor acquisition,
per-node deployed latency or a resource policy's task quality.
`data/frontend_grants.py` defines ordinary request/token codecs and a control
trace validator for a proposed pre-perception resource boundary. Its scripted
schedules and independent literal replay check timing, conserved permissions,
duplicates, terminal reservations and message bytes. They execute no perception
or learned policy. `data/delivered_inference.py` extends that ordinary instrument
to three-node rings and explicit cheap/full output frames, per-hop costs, sink
cache versions and a fixed delivered-output readout. Full fixture access occurs
only after a node receives permission. Scoring at window close precedes the next
resource decision; remote outputs arrive after their paid routing hops. The
separate literal replay checks complete streams, cache states, rational readouts,
terminal reservations and scripted KEEP/TRANSFER branches. Constructed fixture
scores qualify this task instrument only; native perception, learned policies,
information-matched controls and the complete resource frontier remain separate.
`data/daphnet_delivered.py` provides the separate ordinary local-perception
prerequisite: original integer rows and clocks, episode-safe 256-sample histories,
32-sample steps, own-node D12/D24 features and equal-node binary scoring. Each
episode pays 224 warmup samples before the first permission and 32 samples before
its first prediction; warmup and terminal tails remain in acquisition accounting.
`run_daphnet_delivered.py` prepares only the consumed subjects 1–6 and fits shared
local affine heads with subject-isolated scalers. Its independent verifier
rebuilds raw indices and direct DFT features, checks saved convex certificates,
quantization, wire probabilities and costs, then compiles and executes a fresh C
head. Frontend and softmax remain float. This prerequisite evaluates no scheduling
policy and does not reopen the old high-rate-mask or conditional-risk task.
`data/widar_headers.py` parses bounded ZIP metadata and Intel CSI Tool record
headers without decoding complex CSI samples. The WIDAR audit retains failed
address assumptions and adapts the same fixed trial to the author's per-user ZIP
layout. It pins response identity, checks selected local spans, caps DEFLATE
output, and compares all retained frame fields with a separate literal replay.
Header compatibility and raw counter progression do not establish clock units,
receiver synchronization, a causal frontend, or inference quality.
`data/widar_csi.py` decodes one record's raw signed channel estimates and scatters
antenna axes using that record's permutation. Python bigint extraction is checked
against an independent C bit walk, including nonzero padding and multi-stream
synthetic inputs. This integer decoder performs no packet scaling or model inference.
`data/widar_frontend.py` verifies full-member DEFLATE size/CRC before interpreting
all records, then forms receiver-local closed 100 ms windows. Cheap header cues
and paid complex-CSI jobs use separate paths. The heavy path uses past-only hold,
per-packet energy-normalized conjugates and a closed-window FFT; output is an
int8 feature vector. Independent unpackbits/direct-DFT and actual future-truncation
checks qualify this operator on two retained members. The streaming state layout
is a proposal; host arrays and operation formulas do not measure deployed memory,
latency or energy. A corrected independent seed-decode counter has a retained
failing regression and a new replay. That operator check evaluated no perception
model or shared clock.
`models/widar_perception.py` forms four closed-window histories and scores each
node-trial equally. The bounded cohort preparer revalidates selected entries
against the pinned central directory before any new payload request.
`fit_widar_perception.py` trains shared six-class linear heads on whole training
trials with FIT-only scaling, then exports integer affine heads to the existing C
kernel. An independent literal replay checks histories, scaling, quantization,
accumulators, metrics, objective gradients and costs. The fixed development
quality gate failed; these components do not admit a role controller or a native
clock claim. Frontend and scaling remain float host references.
`diagnose_widar_fit.py` filters the parent manifest to FIT before opening NPZ files
and decompresses only allowlisted source/parameter keys. It measures offline
centroid repeatability and separates input, weight/bias and interaction rounding
errors. A separate implementation shares authentication but recomputes the math.
Whole-trial centroids use future observations and are diagnostic summaries only.
`fit_widar_reference.py` evaluates fixed header centering against raw heads with
the same first-window references, validity flags, history and named state.
Training scalers and heads use one repetition per fold. Direct centered features
must match reconstruction from the reference-aware raw transcript, followed by
exact integer C parity. The fixed eight-fit benefit test failed in both directions;
its inputs and costs remain useful controls, without admitting a role mechanism.
`audit_widar_readout_position.py` selects three predeclared recording-relative
times from unchanged raw crossfit predictions. It charges every earlier frontend
job and scheduled head, including warmup; state payloads remain per-node counts.
Both folds support a separate one-second endpoint challenge. This does not change
the failed average-window gates. A later endpoint task must also compare the
ordinary last-four-heavy-window schedule against always-on processing and require
identical final features and integer outputs.
`prepare_widar_endpoint.py` implements that challenge with a cutoff parser that
stops at the first later header, full-member CRC admission, and ten explicit
endpoints. Independent unpacking and direct DFT verify every prefix. The frozen
heads fail the new-unit quality gates. Static suffix jobs reproduce final raw
features, quantized inputs and C accumulators exactly with four heavy windows and
one head call per node trial, versus ten windows and seven calls.
`audit_widar_endpoint.py` and `replay_widar_endpoint_head.py` retain the negative
quality result, all receiver/trial scores, paired descriptive uncertainty and
reference work counts. These host counts exclude physical energy and latency
claims; the classifier head alone executes in int8.
`diagnose_widar_endpoint.py` limits a later geometry diagnostic to consumed FIT
and challenge endpoints plus frozen mean/std normalizers. The pure
`widar_endpoint_diagnosis.py` enumerates within-receiver pairs, fixed feature
blocks, clipping and distance distributions; a separate scalar replay checks
every pair and quantile. New-to-FIT same-class distances are smaller than FIT
same-class distances in all four primary comparisons. This rejects the specified
excess-displacement pattern without establishing data adequacy or a failure cause.
The next step audits official DFS source dependencies; ordered frequency history
and constant centering already exist in the current frontend.
`audit_widar_source.py` reads a bounded ZIP directory and six frozen source/license
members from the author archive. `widar_source_archive.py` checks exact local
spans, full source CRC and text format; `replay_widar_source_audit.py` independently
uses stdlib ZIP over retained spans and rejects missing bytes. Author code is
inspected as text and never executed. It uses whole-trial reference/amplitude
statistics and PCA, plus centered STFT support; forward filtering alone does not
remove those dependencies. The next ordinary reference isolates coherent channel
projection from incoherent power pooling under the existing causal windows.
Operator correctness and complete cost accounting must precede any quality test.
`data/widar_projection.py` implements the qualified local operators: incoherent
power pooling, compiled uniform coherent combination, and a shared training-only
rank-one complex projection. It retains the existing windows, masks, centering,
frequency bins and int8 feature format. `qualify_widar_projection.py` binds each
vector to its training repetition and accounts for projection, FFT and calibration
work. Independent scalar packet math, direct DFT and SVD verify the retained
inputs, covariances, features and costs. This qualification makes no quality or
hardware-speed claim. `fit_widar_projection_quality.py` then trains eight new
matched heads on seven prefix readouts per training node and assesses only the
other repetition's one-second endpoint. It reads only the qualified cached cheap
and heavy feature keys. `replay_widar_projection_quality.py` independently rebuilds
rows, scalers, convex certificates, quantization, C accumulators, metrics and the
paired decision. All numerical guards pass, but PCA quality fails in one fold;
the frozen two-fold criterion closes this opportunity. Neither the other fold's
success nor fewer reference FFTs establishes an actor or physical speed benefit.

`ACTIVE_RESEARCH_STATE.yaml` selects the active work. The bounded LOCATA posterior-policy
branch is closed after its frozen legal-utility gates failed; its fits and replay code remain
retained evidence. Plaine Morte's clock-only audit found no all-13 overlap in its reserved
development dates, before opening weather values. Grand St. Bernard's clock audit and rejected
v1 cohort are retained; the single prospective calendar-model revision independently
qualified a 21-node, 14-day conditional development population. The bounded native Ta
processing screen uses `configs/tasks/sensorscope_processing_opportunity_v1.yaml`,
`scripts/data/prepare_sensorscope_processing.py` and
`scripts/data/evaluate_sensorscope_processing.py`: source authentication precedes scoped
column-9 parsing; quality admission precedes causal policy scoring; all executed bins
are charged. A separate implementation reproduces F0's source transformation,
policy trajectories and costs on the same retained data; all three admission gates
are negative. Its post-hoc identity/freshness attribution uses
`configs/tasks/sensorscope_processing_diagnosis_v1.yaml` and preserves those results.
The follow-up found frequent recorded minima of -1 C and primary documentation of
erroneous -1 C readings in the deployment. The physical-temperature target remains
unadmitted; no replacement missing-value rule or filtered rerun is used.
CASAS source qualification uses `scripts/data/inspect_casas_source.py` and
`scripts/data/collect_casas_clock.py`: an exact member is authenticated before clock
fields or a first-date schema prefix are decoded. This establishes source readiness,
not activity-label validity, measured node synchronization or a role result.
`prepare_casas_activity.py` separates fit-only PIR count arrays from private
provider BEGIN targets on a fixed 10-second clock. `audit_casas_workload.py`
quantifies sparse raw forwarding and burst caps before any neural payload claim.
Both have separately implemented replays; development values remain closed.
`audit_casas_compact_wire.py` adds source-timestamped compact counter and H30
summary packets, using the canonical codecs in `data/casas_wire.py`. It retains
every event-push and cyclic K2 packet, charges all-node counter/history work,
and preserves every budget overflow. Full reliable raw event push reconstructs
the history exactly; omitted K2 reports create a separate information boundary.
Neither larger history packets nor that representation gap establishes task value.

`models/casas_capture.py` and its C kernel implement a separate current-parcel-only
integer instrument, fixed three-code plurality cache and exact finite-state capture bound.
`scripts/experiments/casas_capture_reference.py` independently checks tensor Bellman values
and causal cache replay. This counterfactual event subscription implies no sensor shutdown,
radio topology or feasible oracle selector; its frozen test lives in
`configs/tasks/casas_paid_capture_headroom_v1.yaml`.

`run_casas_local_history.py` is a separate day-blocked FIT instrument. Shared
11-class local encoders use own H30 state and integer normalization lookup tables;
`models/casas_node.c` joins ring updates, lookup, int8 inference and context encoding
in a host reference. The receiver remains a host float model. `casas_context.py`
owns context packets and knownness/freshness features; `casas_direct.py` owns raw
FIFO/LIFO queues, reliable-silence semantics and exact-history controls. Independent
model and source-time packet replays check retained artifacts without rerunning
optimization. All-node sensing/history and every eligible inference remain paid.
The fixed pilot gates reject the learned representation despite improved F1 over
its current-input cut: a direct LIFO raw control performs better with fewer bytes.
This is an exploratory single-home result, with no role or fresh confirmation claim.
The original timestamped FIFO/LIFO queue and mandatory own-history arrays exceed
the declared total state allowance when counted together. Their comparison qualifies
the communication budget only; an appended qualification preserves that limitation.
The subsequent `run_casas_queue_ring.py` implementation shares H30 count rings with
a pending bitmap. Four complete C streams match every packet, expiry and retained
state against a separate Python oracle and the old wire references. Its private
persistent payload is 143 B per node including the charged clock; host storage with
padding is 144 B. This qualifies the new implementation against the 247 B allowance,
without assigning that storage retrospectively to the old queue or measuring MCU RAM.
`run_casas_common_receiver.py` then fits one scaler and head on the two raw policies.
The LIFO advantage persists under that common head; independent model, feature,
probability, cost and metric replays agree. This controls head adaptation, while
leaving source age, missingness and received-content pathways intertwined.
`run_casas_decoder_utility.py` tests one train-only change in supervision: frozen
fused-decoder counterfactual losses become local soft targets at the actual cached
source clocks. Same-capacity hard-label and current-input cuts, full ridge certificates
and separate literal-counterfactual/integer replays guard the comparison. The fixed
one-round surrogate worsens joint training NLL relative to the original codes, so it
closes before any new assessment. This rejects that surrogate and preserves the
broader question of globally trained coding and paid resource state.
`run_casas_pendingrecord.py` compares two fixed ON/OFF record priorities with LIFO.
Its versioned C sender retains the qualified rings and emits scratch inspection counts;
`data/casas_pendingrecord.py` reconstructs conservative receiver knowledge from public
grants, packets and empty queues. All three policies share one readout, with original
separate-head LIFO retained as a quality guardrail. Both fixed priorities lose macro-F1
and require more wire bytes and inspections. Independent full-timeline receiver, model,
probability, metric and cost replays retain that negative result. This does not settle
other content policies or the untested choice of a static node allocation.
`run_casas_static_pair.py` then freezes a train-only selector over all 465 unordered
node pairs with ten purged day folds, selecting pair [2,8] before assessment. Its
generated C changes only the query declaration, charges the immutable two-byte pair
descriptor (145 B logical, 146 B host), and retains the qualified raw/H30 machinery.
Common and matched separate readouts were both certified and independently replayed.
The static pair lowers NLL and TX bytes but lowers macro-F1 by about 0.08 in both
readouts; both the primary-advantage and secondary empirical-tolerance gates are
false. This is exploratory consumed-FIT development evidence, not confirmation or a
role, int8-novelty, best-static, or population claim.
`run_casas_paid_lease.py` adds a stateful paid sender/receiver clone and a fixed
control-only lease calendar. Two outer five-day blocks select nested static pairs
and freeze task and utility models using only their opposite training blocks; full
source-time independent fork replays reconstruct each branch from the day reset.
The learned lease policy loses to alternating leases on macro-F1, NLL, TX bytes and
slot work, closing this fixed predictability baseline. Its control tick uses a new
186 B aggregate-RX envelope, explicitly not the original 12 B cap. This is neither
a role/int8/confirmation result nor evidence against all utility mechanisms.
`audit_casas_paid_lease.py` applies those frozen models to retained rows, lease
targets and boundary snapshots. Its separately implemented arithmetic replay
confirms a train/held loss-order reversal and sensitivity to the policy's own
history. These diagnostics motivate a size-matched teacher-data-inclusion test;
they do not identify label-reuse causality or held conditional regret.
`run_casas_teacher_exposure.py` tests that question with paired teachers using the
same three-day base and equal numbers of hash-selected target-day or donor-day
onsets. It retains the fixed action pair, deployment head, lease calendar and
utility fit. Target-day exclusion lowers closed-loop NLL in both outer folds and
uses fewer TX/RX bytes, while macro-F1 falls. Independent roster, objective-gap,
target, ridge, source-time trajectory, metric and cost replays confirm this
conditional protocol effect. Temporal composition, class support, normalization
and feature coverage still differ; this is neither a pure label-reuse effect nor
a role contribution. The separately versioned summary adapter corrects only a
component-name parser and preserves the original failed summary and verifier.
`run_casas_query_authority.py` replaces global mode broadcasts with addressed,
expiring six-byte grants. Nodes query only from a received token and their public
clock; expiry pays for handover without free revocation. Persistent grants beat
per-query grants for the fixed contextual policy under the original aggregate
12-byte RX limit, while cyclic grants alone become worse. Full scalar-token and
source-time replays confirm the trajectories, costs and quality tradeoffs. This
qualifies a known persistent-interest protocol; the benefit of conditional
allocation over a training-only public mixture is tested separately.
`run_casas_context_clock.py` freezes a public mixture from each outer training
block's contextual choices before any new held clock run. The contextual policy
has a small first-fold gain and exactly ties the all-static clock in the second;
its strict two-fold gate is false. All 23 producer stages and 23 independent
replays pass. This closes actor investment on that fixed action set. A new codec
must distinguish exact raw-record knowledge from lossy code history, account for
its retained reconstruction state, and include a generic encoder with the same
local grant/transmission transcript before any role or int8 contribution claim.
`run_codec_state_semantics.py` checks that distinction in a finite source-free
instrument. Literal sender and wire-only receiver states agree after grants,
authorized silence, raw-ring overwrite and reference expiry. A separate literal
replay and rational state DP verify all 1,104 codebooks. Observation-only,
ordinary temporal, structured delta and generic finite-state families have the
same optimum under this IID law; the delta family compiles into the generic
family exactly. A received lossy code can correspond to several raw windows.
The mask-only counterexample also changes the grant transcript, so it cannot
establish an advantage over a comparator with matched information. The six-byte
host ABI sketch excludes model parameters and inference scratch; it is not a
full node RAM qualification. These are semantic and class-inclusion results,
not native efficacy or a new coding contribution. Exact results and their
independent checks are retained under
`outputs/p1r_activity/codec_state_semantics_v1/replay_summarize/result.json`.

For the proposed bounded common-code state, write the sender state as
`s=(raw_ring,pending,ref,age,token,clock)`. Its legal inputs are its own new bit,
literal received grant and local clock; its own transmitted code is derived
locally. Each tick shifts and masks the private ring/pending fields, ages and
expires the reference, receives a next-tick token, and conditionally emits a
code or authorized empty response before consuming the token. A generic
transcript-state implementation can use `g=s`, the same initialization and the
same update function. Induction over the six legal epochs preserves every
state, report and decision; 621's literal traces and compiled descriptors check
the construction. This is an ordinary reference-cache FSM, with no state
compression rule beyond what that optimized generic implementation also uses.

| Accounted finite-instrument component | Proposed state | Matched generic implementation |
| --- | --- | --- |
| Live state fields in `semantics/layout.json` | 13 logical bits; 6 bytes in the demonstrated host ABI | Identical fields and layout |
| Read-only codebook descriptors (`F`, `U` in the config) | 6 + 4 effective bits | Identical descriptors |
| State update and temporary values | Same transition graph | Same transition graph |
| Decoder reference and expiry | Retained at the receiver | Identical receiver state |

This construction ties by definition and checks correctness. It does not
measure host runtime or qualify full scratch/MCU memory. The current proposal
has no separately specified mechanism or resource/learning delta, which closes
its contribution claim. Future methods need not beat their own compilation.
Require a named rule, decision preservation or a bounded error, and a prospective
resource or finite-budget learning advantage against explicitly specified,
independently motivated baselines after ordinary optimization. Reject claims
already attained by those baselines, or dependent on unmatched information,
capacity, update opportunities or incomplete costs. Exact same-transition
compilation must tie and retain the original parameters and training cost.
For storage claims, match information and resource ceilings and measure actual
persistent, temporary, parameter and decoder bytes; identical actual memory
would erase the quantity being tested. A specific learning-efficiency claim
does not first need a positive memory-saving claim.
The general common-information formulation
already covers coordination through shared histories and sufficient states
([Nayyar et al., §§II–III, §IV-A, Theorem 4](https://arxiv.org/pdf/1209.1695v1)).
Its information is common to all relevant controllers; a pairwise sender/server
transcript is not automatically common to other nodes. Slower role selection,
restricted action spaces and proposed learning/transfer benefits also already
appear in [RODE, §§2.1–2.2](https://arxiv.org/pdf/2010.01523v1). Neither supplies
a new AutoRole cost or learning delta. The current coding contribution is
closed; these semantic components remain available for a different, explicitly
specified hypothesis.

One ordinary statistic screened after 621 is a receiver count-expiry ring with
`q(x)=min(x,1023)` for each nonnegative received ON/OFF count. For any live slot
set `S`, `min(sum(q(x) for x in S),1023)` equals
`min(sum(x for x in S),1023)`: if any count reaches the cap both sides saturate;
otherwise every term is unchanged. Retain the same knownness bits and expire
each source slot at the same time. Capping preserves zero/nonzero status and
`min(x,31)`, so `receiver_features` current counts, ages, rolling counts,
known fraction and context fields all remain equal. A fixed head therefore
receives identical features and probabilities after every legal update.
This is a sufficient receiver representation for that fixed readout contract,
not permission to alter exact raw packets or a sender's outgoing queue.

There are 1,024 capped levels, so a packed count needs 10 bits rather than the
raw field's 16. This is a symbolic packing opportunity; `uint16` arrays consume
the same space after capping. Packing/update work, temporary values, knownness
and decoder state remain chargeable. A named ordinary saturation-aware packed
ring obtains this same representation without a new role mechanism. Reject it
as the next research contribution and retain the identity as a possible
baseline optimization. The qualified sender still retains exact raw counts
for later reports and expiring-sum updates; receiver capping does not establish
a smaller exact sender state or shared local int8 role value.

DiPCo uses `inspect_dipco_headers.py` for exact WAV headers and
`collect_dipco_signal.py` for a fixed FIT waveform prefix and local frontend.
`run_dipco_base_pilot.py` keeps provided utterance-interval targets private and
compares small shared classifiers with inexpensive acoustic controls. The
single-recording pilot does not establish sample synchronization or role value.
`fit_dipco_convex.py` fits fixed training-only bases with fully regularized softmax
heads and records a conditional objective-gap bound. The separately frozen
`collect_dipco_convex_check.py` and `evaluate_dipco_convex_check.py` compare those
specific pipelines on a new development recording. Earlier failed optimization
gates remain failed; neither test accuracy nor this bound admits a role policy.
`audit_dipco_errors.py` retains those whole-sample scores while describing
interval changes, overlap coverage and feature support on consumed recordings.
`prepare_dipco_fit_coverage.py` screens one fixed training interval before
`collect_dipco_fit_extension.py` acquires its waveforms. The separate extended
fitter refuses array reads and training when that source gate fails.
The acoustic-proxy audit characterizes delay estimates without validating a
clock. A separately versioned local-timeline study records its posthoc source
qualification revision and preserves the failed joint gate. `int8_linear.py`
and the host C reference cover the affine classifier core; preprocessing stays float.
`evaluate_dipco_paid_timeline.py` defines a separate conditional benchmark on provider
nominal timelines. Its causal environment releases only paid reports; explicit packet
codecs and hypothetical delivery delays support static, history-value-cut and cheap
centralization controls. This mathematical benchmark preserves the failed physical
joint qualification gate and does not establish synchronization or a role contribution.
The finite coordination validity instrument uses
`configs/tasks/paid_coordination_validity.yaml`. Neither admits a trained role
policy. Evidence is
registered once in `EXPERIMENT_INDEX.jsonl`; source identity and retention rules are in
[`docs/datasets.md`](datasets.md) and [`docs/evidence.md`](evidence.md), while deterministic
coverage is organized by [`tests/SUITES.md`](../tests/SUITES.md).

## Local model

Each node owns a local state and executes the same cell:

```text
sensor + validity mask -> sensor encoder
mailbox rows + age/link/validity -> message encoder -> invariant aggregation
local state + both encodings -> state update
state -> role/action, outgoing message, and task heads
```

Mailbox aggregation is permutation-invariant and bounded by a fixed number of slots. There are no
per-node trainable weights. Centralized tensor execution is allowed during host training, but the
deployment interface remains node-local.

## Actions and roles

The default roles are SLEEP, SENTINEL, SCOUT, RELAY, and REPORTER. They are useful only when they
change concrete work such as sampling cadence, compute cadence, listening, transmission, payload,
or forwarding. The reusable behavior table is in `configs/default.yaml`; firmware equivalents are
in `firmware/nrf52840/src/roles.cpp`.

Continuous-role code interprets shared role-head outputs as resource gates. Legacy discrete roles
remain a comparison path. Neither interface alone establishes a scientific benefit.

For attribution, let a node's complete state be `(history, role, timers, caches)`. A generic
controller can store the same bytes and execute the same transition, message and action functions.
Starting from equal states and coupling any randomness, induction gives equal actions and
messages, hence equal subsequent paid observations and execution costs, even for active sensing.
Thus an exact compilation of a role controller must match it. This basic equivalence argument is
a validity condition, not claimed as a new theorem. Capacity includes state bytes and realizable
transitions as well as model parameters; the argument does not require a large lookup table.

Consistently permuting role labels and their decoder must preserve behavior. Resetting role state
can also delete history, and cannot alone establish a role-specific effect. A useful contribution
must identify a concrete information, resource, protocol or learning mechanism against explicitly
specified controls. A fixed compiled schedule and an exact compilation are different controls.
[RODE](https://openreview.net/pdf?id=TTUVg6vkNjK) already uses slower role selection with faster
primitive actions; [ROMA](https://proceedings.mlr.press/v119/wang20f.html) already learns dynamic
role-conditioned policies. Neither temporal hierarchy nor renaming internal state establishes
AutoRole's novelty. The [common-information approach](https://arxiv.org/abs/1209.1695) also
already derives decentralized prescriptions from shared information. The small coordination
instrument checks these attribution boundaries; it does not establish a native task, shared
int8 neural inference, or safe operation under lost messages.

## Graph and timing boundaries

The code distinguishes sensing geometry, physical/radio reachability, and algorithmic message
selection. A dataset graph or geographic coordinate set must not be relabeled as measured radio
connectivity.

The causal episode and routed transport modules enforce ordered cuts: decisions are committed
before current information becomes available, message delivery is delayed according to the
transport result, and requested logical work remains separate from retry-inclusive physical work.
The generic causal-field benchmark also has a legacy abstract-topology path; its outputs must not
be mixed with shared-physical-world results.

## Host and firmware boundary

The WEAR logical-export instrument connects `data/wear_source.py` and
`data/wear_masked.py` to `models/wear_training.py`, the shared affine/ReLU6 integer
classifiers, and `models/wear_evaluation.py`. Acquisition attempts and valid source
payloads have separate counters; only paid valid observations enter each node's
100-row history. Coverage fusion uses that paid history and retains every target.
Its symmetric 127-scale features and Q30 hidden requantization are a separate host
contract from firmware Q7. Offline source validity does not establish physical
dropout, radio delivery, energy, or measured latency.

`models/deployment_matched_training.py` provides a host training interface for
the fixed 18-32-ReLU6-19 graph. Its forward loss uses the deployed integer
quantizer and kernel. Backpropagation differentiates an explicitly frozen local
surrogate; it does not differentiate the discontinuous integer objective.
Training variables and optimizer state remain float64. Synthetic qualification
does not establish native quality or a role/resource benefit.

`models/wear_joint_objective.py` applies that same shared INT8 18-32-ReLU6-19
graph independently to the four local vectors in a group. Its only training
intervention is the grouped loss: `INDEPENDENT` averages four per-view CEs and
`JOINT` applies CE to their mean dequantized logits. Both retain the exact
integer forward path, frozen-error surrogate, and once-per-step weight L2.
`models/wear_joint_pool.py` and `models/wear_joint_pool.c` separately pool
four score vectors in INT64 with first-index ties, or commute the shared final
affine layer over valid nonnegative hidden codes. The latter applies the output
bias once per valid entry, so its compiled twin covers unavailable startup
entries as well as duplicated own-only entries. Packet codecs and causal
age-aligned/mixed cases retain validity explicitly. Their arithmetic, payload,
and storage counts are logical accounting only; they do not demonstrate
physical synchronization, radio delivery, energy, latency, or efficacy.

`scripts/experiments/wear_joint_reference.py`,
`wear_joint_metric_reference.py`, and `wear_joint_effect_reference.py` are
independent NumPy/scalar audit references for, respectively, optimizer and
integer-forward checkpoints, fixed-19 metric/pooling calculations, and
recording-level confusion-derived contrasts. They deliberately avoid producer
imports. These components define source-free correctness boundaries; no native
experimental efficacy conclusion follows until the frozen protocol is run and
its retained checks are evaluated.

`data/wear_temporal_bins.py` and `models/wear_temporal_bins.c` consume canonical
402-byte paid-history snapshots and preserve the original 18 features while adding
16 chronological-bin, sorted-triplet-bin, or zero-padding codes. The C CLI streams
snapshots and writes 34 feature bytes plus separately scoped operation counters.
`models/wear_temporal_training.py` trains the fixed 34-32-ReLU6-19 host graph using
the existing float objective and integer exporter. These are sourcefree-qualified
baseline instruments; native recording comparisons require their frozen task protocol.

`data/wear_waveform.py` and `models/wear_waveform_pack.c` build both complete
100-by-4 XYZ/validity views from the same snapshots and charge their common sorting
work. `models/wear_waveform_conv.py` and its C kernel implement the shared
100-to-20-to-4-to-1 convolution graph; `models/wear_waveform_training.py` binds int8
inputs to sealed float64 optimizer checkpoints and converts only sampled batches.
The waveform instrument has synthetic numerical qualification. Native quality,
role effects, and physical costs require separate evidence and task protocols.

Host code provides dataset adapters, simulation, training, quantization, export, capacity checks,
and evidence validation. The nRF52840 firmware provides the shared local int8 runtime, bounded
mailbox, role schedule, UART relay protocol, and optional direct-radio build path.

Exported headers bind model dimensions and weights. The current integer contract uses signed Q7
weights/activations, int32 accumulation, explicit rounding, and saturation. Python and compiled
C++ golden tests cover this boundary; see `docs/integer_inference_contract.md`.

The fixed gas 32→10 and 32→32→10 incremental kernels live in
`models/gas_incremental.h/.c`. The caller supplies model, persistent state,
workspace, input and output storage; optional logical counters occupy a separate
object. Reset uses invalid −128 input/hidden sentinels, and later calls update
from the last actual invocation. `models/gas_incremental.py` explicitly loads a
caller-built library with `load_gas_incremental(path)` and exposes `.affine(model)`
and `.mlp(model)` runners with the reference `infer`, `state`, `counters` and
`reset` interface. Importing it performs no compilation or library search.
The ctypes bridge retains host objects and copies inputs/outputs. C struct sizes,
explicit workspace and compiler stack reports are separate accounting domains;
they do not establish whole-pipeline or target-device peak memory. Numerical
kernel substitution leaves the surrounding actor, frontend and receiver in Python.
Counter parity concerns the reference's abstract primitive/array-traffic schedule.
Additional C state scans, validation, loop control and telemetry are excluded;
`state_read_bytes` therefore does not measure executed C memory loads.
Policy, flattened-H8 and prestimulus rollouts accept an optional already-loaded
`kernel_library`.  Without it they retain the Python/v4 trace and numeric path
unchanged.  With it, fixed-width C runners emit a separately bound execution
record (library hash, ABI payload sizes, successful-call hashes/deltas and
final instance state) and opt into the receiver-buffer observer.  The public
validator checks per-call record/counter consistency and final-state hashes; it
does not independently replay every numerical call.  The loaded host library
reports ABI `sizeof` values separately. Workspace reservations plus named
payload capacities remain partial evidence, excluding compiler stack and
whole-process or physical RAM.
New libraries can expose the separate observed-infer ABI with seven `uint64`
payload-traffic fields. The public C rollout then emits execution record v2;
old libraries and retained v1 reports keep their original interpretation.
Version 2 observes source-level model/input/state/workspace/output accesses,
including validation and repeated scans, separately from the unchanged17
abstract counters. Its bridge records the actual32-byte strided-input copy,
40-byte C output and40-byte returned NumPy copy, releasing temporary aliases
before transfer. Weak-reference checks exercise those releases. In v5, C
payload traffic plus bridge copies replaces the already-charged abstract
kernel state traffic. Workspace reservations plus the maximum known phase
capacity remain partial; caller ownership, gate, codec, parser and construction
work still prevent complete buffer coverage. These are source-value accesses,
not measured CPU loads, allocator traffic, energy or latency.
When the explicitly loaded library also exports the observed C gate ABI,
gated actors and the flat H8 control execute the frozen30-code feature and
strict-threshold decision in C. Nine30-byte caller workspaces and the declared
typed model/threshold binding are retained separately from ABI padding.
Five source-value traffic fields and named input/output-copy events extend
the partial v5 vector. Older kernel-only libraries retain Python gate work
and its missing traffic/lifetime components.
The optional canonical wire observer brackets actual pack/unpack and cache
or belief-copy operations. Packet bytes, decoded values and successful call
ordinals are bound to the actor's frame schedule. Weak references observe
decoded ndarray lifetimes across operations, including a360-byte nine-score
batch; each operation's owned peak remains a different quantity. Receiver
scales and paid cached scores reconstruct fusion codes and feedback before
gate-context validation. Constructor/model loading, host validation, raw
token/parser work and other caller ownership still prevent full
buffer coverage; no physical-RAM or all-instruction claim follows.
An optional `caller_return_execution_record` observes actual kernel-return
`int32[10]` arrays through weak references. Caller aliases are released after
gate use or score encoding, before the next kernel, receiver ingest or fusion.
Its event replay binds allocation/release hashes to the concrete C calls and
the frozen action schedule. Returned-array writes already belong to the kernel
bridge and are not charged again. This closes only the model-return subset:
cache copies, synthetic contexts, packets, retained predictions, construction,
validation and raw parsing remain outside it. Releasing an actor input view
also cannot establish release of a caller-owned base array.
Libraries with the optional observed-initialize ABI also record the shared
kernel's model copies, ctypes zero allocation and C model validation/state
reset. The trial binds these constructor records to each actual kernel
instance and pays their source-value traffic once. Later explicit resets
retain separate C validation/reset records with no new host allocation events.
Persistent model/state capacity and already reserved
workspaces are not added again as transient buffers. Host validation, other
component constructors and raw-token/Decimal work remain missing; this subset
does not complete either full buffer axis or establish physical memory use.
Streamed rollouts can explicitly enable `observe_raw_payloads`. A separate
record aggregates actual selected-node/bin parser signatures, parsed i64
channel sums and result digests, plus ASCII normalization and JSON/frame
temporaries. Its validator reconstructs the consumed int8 feature digest from
the parsed sums and frozen ratio formula. Digit tuples use a declared uint8
value representation; this describes surfaced logical values rather than
Python tuple storage. Bigint bit lengths are metadata and are not charged as
packed-byte allocations. Non-ASCII numeric strings remain accepted with an
unknown storage-width marker. Opaque Decimal, bigint, string, JSON and iterator
work and other missing domains continue to prevent complete buffer coverage.
The prospective `gas_deployment_cost_domain_v1.yaml` inventory separates22
finite payload owners from source adaptation, training, evaluation and audit
runtime. It preserves all17axes and every previous incomplete report; it is
not an evidence-closure flag. `scripts/experiments/audit_gas_pilot_readiness.py`
validates the inventory's code anchors, retained generated reports and indexed
terminal archive metadata without opening archive bodies. Exit2 means the
audit completed but native prerequisites are unmet; `--audit-only` changes the
process status only. The existing joint evaluator and scientific gates remain
authoritative. Neither a valid inventory nor code-source availability means a
complete UCI catalogue, native performance or publication readiness.
The opt-in `observe_ownership` path adds source-site frontend, gate, belief,
receiver and local-policy initialization records and caller ownership evidence.
Typed zeroing/copy writes are independent of capacity; empty frontend ring and
history reservations produce no initialization writes. Nullable clocks remain
unresolved. Named context and cache-copy arrays have weak-reference release
evidence. Packets and predictions transfer from production to retained audit
records, so their transfers do not assert physical deallocation. Actor locals
end at those transfers, including held predictions and terminal H1 feedback.
The validator replays values, multiplicities, phases and last uses against
actual C calls, wire bytes and receiver fusion. Phase peaks combine coexisting
contexts, runtime slots and producer scratch while sharing receiver outputs;
workspace reservations are added once. Historical reports retain their values
and incomplete labels. Parser compatibility, constructor/validation temporaries,
nullable controls, local-cache L1 scratch and source/audit reconciliation still
prevent full buffer coverage. The independent flattened actor keeps its actual
borrowed context schedule; equal predictions do not imply equal copy traffic.
The additional `observe_finite_payloads` opt-in requires the concrete ownership
path. It executes LOCAL_CACHE L1 widening/subtract/absolute/reduction operations
with operand hashes and weak array-release evidence. Its traffic replaces the
remaining L1 subset while deducting the cached 32-byte read already paid by
legacy state counters. The same opt-in stores nullable last-decision clocks in
five actual packed bytes: a uint32 value plus a validity byte. Zero and
UINT32_MAX remain legal values, distinct from no previous decision. Each clock
adds one byte to the prior four-byte declared guard capacity. The new report
replaces old abstract clock reads/writes with actual accessor traffic, including
bookkeeping reads, rather than adding both totals. Reset writes and initial
zeroing are distinct real operations; alias views share the five-byte store.
Historical reports and the broad legacy API remain unchanged. This resolves
the two named components for the explicit opt-in path. Boundary-validation
arrays, other constructor temporaries, deployed parsing and source/audit
reconciliation still prevent full buffer coverage. A future member-byte parser
can use the existing ASCII/8192-character source adapter as an explicit versioned
interface; it is not equivalent to the broader Decimal/tuple/Unicode parser and
needs its own qualification and eventual native schema admission.
`gas_ascii_member_parser.py` implements that separate versioned byte-field
interface. It scans original ASCII without a normalized-text allocation, uses
a real 1024-byte digit workspace, checked int64 accumulation and digitwise
ties-even rounding. Its rejection semantics bind the probed 64-bit C Decimal
constructor limits with InvalidOperation trapped; it does not reproduce ambient
Decimal context side effects. An independent regex/reference audit reconstructs
scalar state, digit prefixes, named loop counts, buffer events and outcomes.
Reference compatibility counters are labeled separately from actual scanner
steps, so diagnostic Decimal/division counts never become executed work.
`consume_parsed_member_sample` accepts checked int64 values without fabricating
Decimal counters. Its input list is borrowed. The legacy path drops its owned
parsed list before the existing raw-observer release boundary. Generated paired
frontends can establish causal-feature and actor equivalence; they do not admit
a native adapter, a new complete cost vector or the unresolved 91/92 layout.
String-to-byte adapter allocation, whole-wrapper coexistence and every retained
737 audit/parser component still require explicit deployment/audit reconciliation.
The lazy gas wrapper records the lifetime of selected 32-byte frontend outputs,
copies them into a 288-byte actor row and releases each feature before transferring
the row. `gas_wrapper_validation.py` checks these events against the bound frontend
schedule. Cost reports add the zero/copy traffic once and combine the known wrapper
and actor payload peaks; sample/token/parser/digest buffers and internal scratch
remain outside that subset, so it does not establish complete peak memory.
`gas_prestimulus.py` implements the frozen confound control: validate the supplied
32→32→10 model before source access, consume bins0–19, infer/report/fuse once at
t20, and reuse that prediction at t21–t80. Its preparation helper repeats each
trial's t20 views60times for the same optimizer row budget; repetitions remain
correlated. Separate training provenance remains the caller's responsibility.
The initialization phase and20-bin frontend costs are explicitly bound and replayed.
Gas cost reports retain the legacy v4 path by default. Explicit `version=5`
composes source fields and typed components, validates mode-specific model/state
schemas and local-policy actions, and derives coverage from all17axes.
`trial_metrics(..., retain_work=True)` supplies separately scoped evaluator work
bound to the actual60×10prediction digest. Model/state axes describe logical data
parameters and reserved capacities, rather than ABI allocation or simultaneous
physical peaks. Missing model/workspace/parser/receiver traffic and scratch keep
the full vector incomplete; a caller cannot override completeness.
Version 5 marks fifteen logical categories complete when their named
executed sources are present.  The two buffer/capacity axes remain incomplete:
their known named payload/capacity subtotals are not a whole-memory or physical
RAM measurement.

Build success, host simulation, and static accounting do not establish radio reliability,
latency, energy, or task quality. Those require separately retained measurements, all of which are
indexed in `EXPERIMENT_INDEX.jsonl`.

The versioned `gas_member_byte_adapter` accepts one explicit 91/92-field ASCII
row and projects selected nodes into an actual int64 array. Its written span
table, token copies, parser workspace and output coexistence are independently
replayed by `gas_member_byte_validation`. The streaming frontend borrows channel
views; its range-validation reads are additional to its consumption reads.
The latter are already included in `parsed_member_input_record`, so the array
record identifies them as a subset. Record retention and host audit storage
are separate from these named logical payloads.

This row projection does not admit a native member. Complete-member source
validation still checks all channels, timestamps, unused tail and EOF/CRC.
Generated lazy-bin integrations avoid read-ahead; a future native flat-row
iterator must explicitly account for a retained boundary row before admission.
`gas_flat_rows.ValidatedFlatGasBins` is the separate generated flat-row source
boundary checker: it validates all 72 resistance fields, timestamp/density,
baseline and ratio guards for every scanned row, retains at most one already
validated next-bin row, and requires an explicit EOF drain plus fixture byte
length/CRC32/SHA256 identity. Actor-prefix success alone is insufficient. Its
synthetic identity result does not admit a native catalogue, FIT/DEV split or
ZIP member; raw-bin/pending-row source peak and audit cost remain unqualified.
It inherits neither full source-cost claims nor physical or scientific claims.
`gas_selected_stream.SelectedGasMemberBins` adds a generated ZIP-member
facade around that boundary: a self-hashed selection and unique original ZIP
central-directory member metadata are checked before opening a FIT or DEVELOPMENT body, while
sealed CONFIRMATION selection is rejected. Its context is single-entry;
logical-bin exhaustion is not EOF, and only an explicit completion call drains
the tail and checks member completion. Early context close never drains
implicitly. ZIP_STORED and ZIP_DEFLATED are generated-wrapper cases only: they
do not establish native provenance, source cost/peak, physical I/O, or science
claims; `ZipExtFile` may prefetch beyond logical row use.
`gas_range_protocol` and `acquire_gas_ranges` are a prepared, one-operation
segmented transport design for offline qualification only. A new scoped owner
authorization must bind exact destination and durable evidence paths before
any request; the operation starts with a one-byte probe, then contiguous
32 MiB ranges only after strict 206/strong-ETag header validation. It rejects
redirects, 200 fallbacks, retries, and splicing prior partials. Durable
prefixes are distinguished from any uncertain suffix; Linux/main-thread
SIGALRM and an external 7200-second hard stop are required, while the
120-second socket timeout is idle-read rather than wall-clock authority.
Transport completion is not ZIP catalogue, native, or scientific admission;
application body bytes are not physical transport traffic.
`gas_cost_partition` preserves each validated v5 axis and raw/audit/clock subtotal
and maps the 22 domain components to bound source snapshots. Complete mapping
means an inventory with explicit obligations; it does not complete costs.

Optional `ValidationPayloadObserver` records actual conversions, masks, widening,
reductions and bounds at the finite model/input/gate/receiver validation sites,
including the separate prestimulus row guard. Independent replay checks operation
order, values, aliases, logical array traffic and weak array lifetimes. Identity
conversions have no payload copy traffic; scalar results are not heap arrays.
Bounded snapshots leave opaque, cyclic or large providers explicitly unreplayed.
Constructor witnesses separately follow belief-code producers and actual model
contiguous copies to last use, retaining their already charged traffic once.
These observations do not turn retained audit arrays into deployment peaks or
complete the remaining parser/interface and cross-domain cost reconciliation.

The versioned byte stream now binds actual selected token parsing to frontend
samples/features and unchanged actor outputs without fabricating Decimal calls.
`JoinedPayloadTimeline` shares source events across row projection, validation,
constructor, workspace, kernel, codec, receiver and caller ownership. Balanced
row templates retain exact multiplicities and coexisting owners; transfer
adoption prevents charging a packet or returned array twice. The prospective
cost cut replaces reference parser arithmetic and traffic, separates source,
audit and evaluator work, and preserves the old reports. Its named payload peak
is independently replayed as a ledger, which does not establish that the source
execution supplied every required owner or permitted lifetime overlap.

The separate v2 domain cut binds constructor fields to C setup hashes and copy
branches, validator roots to actual actor/model/receiver sources, and accepted
validator intermediates to exact named producer results. Its source-pinned
clock cut partitions each unchanged getter's complete 1-byte or 5-byte payload:
rewind guards and state writes are deployment work, the final counter-only
getter is audit work, and the sum conserves the historical access total.
Qualified traffic and source-complete peak coverage have separate admission
conditions. A balanced timeline can still accept a recomputed external-domain
relabeling; complete peak/full17 admission requires an independent expected-owner
bijection and lifetime-order checks. Generated layouts do not admit native data.

Optional source witnesses now attach namespace/call identities to concrete
global owners and resolve ndarray-base/byte identities for borrowed reads.
The source-owned verifier authenticates a generated execution through the
frozen Git index, binds source order and validation/checkpoint intervals,
checks exact producer aliases and weak/audit-transfer last use, and validates
the parser/adapter row lifetime recipe against original bytes. The resulting
deployment/workspace peak is a union of unique named owners. Separate source
marker copies and offline evaluator peaks remain partial. Full logical cost
qualification applies only to actually checked source-witness-v2 units; old
source-v1 records keep their incomplete status. No physical RAM claim follows.

All thirty frozen generated width-92 seed/mode units now pass source-v2 owner
and declared deployment-cost qualification. These are deterministic software
qualification cases, not independent native trials or an efficacy result.
Persistent L1 and receiver/model size-only reads must keep their explicit
unobserved persistent identity; they cannot claim a live transient owner.
Concrete read/write identities must also cover the declared byte capacity.

## Deferred simulator visualization

The planned demonstration is a client of the real simulator, not a second execution model. A
versioned live/replay trace will expose the physical/sensing topology, modeled or measured radio
topology, and actual paid information-flow topology in one coordinate system. Interventions will
be queued at explicit causal cuts and recomputed by the simulator. Frontend work begins only after
the selected scientific task, timing and accounting schema survive fresh confirmation; see
[`simulator_visualization.md`](simulator_visualization.md).

## Retired material

One-shot experiment modules, copied contracts, terminal registries, append-only planning logs,
fleet/unattended automation, and paper scaffolding are not part of the active architecture. They
remain available in Git history when a historical audit needs them.
