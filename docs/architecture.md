# Architecture

## Scope

AutoRole-Tiny targets homogeneous nRF52840 sensor nodes. Every node runs the same firmware and
model parameters. Node behavior may differ only because its local sensor input, mailbox, link
observations, resource state, and recurrent state differ.

The repository contains reusable implementation mechanisms and historical evidence. It does not
currently claim an admitted end-to-end autonomous-role result.

## Code and evidence boundaries

Reusable components and their entry points are listed in [the repository map](repository_map.md).
The [research question](research_focus.md) separates common compute modulation from changes
in agent priority. Source decisions, clock domains and frozen protocols remain authoritative.

CASAS metadata and clock checks authenticate the exact member and time cuts.
The FIT preparation separates PIR counts from evaluator-only BEGIN annotations.
Parent module digests refer to the recorded Git commit. The live reader and its
shared archive helpers are separately bound to their own launch commit.
SensorScope-specific commands are now in the [historical tree](repository_map.md#historical-checkout).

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
already derives decentralized prescriptions from shared information.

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

The [host batch API](host_performance.md) compiles the fixed trajectory model
and calls the firmware step for every record. The Python integer reference
retains its step interface and numeric counters. Its dense operations widen to
int64 before multiplication and preserve the signed half-away Q7 shift.

The optional fixed-decimal C reader accelerates the offline gas feature adapter.
It neither changes the source-accounting path nor qualifies a native member.
The event, lifetime and traffic checks below describe their original measured
implementations. A different adapter needs its own cost evidence.

Host code provides dataset adapters, simulation, training, quantization, export, memory estimates,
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
