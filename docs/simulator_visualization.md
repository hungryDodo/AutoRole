# Simulator visualization roadmap

## Status and purpose

This is a deferred mainline deliverable, not a second simulator and not evidence by itself. Work
starts only after one task, causal cut, topology model, accounting schema, and held-out result have
survived fresh confirmation. Until then, scientific code may expose a small stable trace boundary,
but the project should not spend time polishing a provisional user interface.

The eventual interface has two jobs:

1. make a real AutoRole execution inspectable at node, link, message, and task level; and
2. provide a reproducible demonstration in which interventions are submitted to the simulator and
   their consequences are computed, rather than animated from a hand-authored script.

The browser is a view and control client. It must never reconstruct hidden truth, invent radio
outcomes, recompute scientific metrics, or silently interpolate missing evidence.

## Current readiness

The user-facing system has not been implemented. Existing pieces are useful seams, not a complete
demo backend:

| Existing piece | Reusable boundary | Missing before D0 |
|---|---|---|
| `network_trace.py` | Ordered network-backend events | Step/cut, graph snapshots, actions, task metrics, keyframes and intervention branches |
| `AutoRoleSimulator` | Lightweight synthetic stepping | Real transport, evaluator, accounting and acknowledged intervention semantics |
| `SensorGraphReplayFactory` | Dataset-backed graph replay | General multi-channel forecasting adapters; its current event label is binary |
| `CausalPhysicalEpisodeStepResult` | Pre/post-sense cuts, actions, routes, faults and three-level work accounting | One versioned public/evaluator event projection and deterministic intervention queue |

D0 should wrap the final selected task runner or `CausalPhysicalEpisode`; it must not present the
legacy lightweight simulator as the authoritative scientific execution.

## Three coordinated topology layers

All layers share node identity, metric coordinates, simulation time, and a selected causal cut.
The default view is a 2D overlay. An optional exploded view lifts the same coordinates onto three
parallel planes; linked small multiples provide a less visually dense alternative.

| Layer | What it shows | Required distinction |
|---|---|---|
| Physical and sensing | Metric 2D/3D node positions, environment boundary, field/event surface, sensing footprint, ground truth where the scenario permits it, prediction and error | Native coordinates versus synthetic placement; observed values versus evaluator-only truth |
| Communication and radio | Potential/active links, range, distance, RSSI/SNR/PDR when available, modeled link probability otherwise, channel, retries, loss and interference | Measured, replayed and modeled links use visibly different line styles |
| Causal information flow | Messages actually sent, forwarded, delivered and consumed; payload class, age, hop path, assignment/responsibility and role-state transitions | Potential connectivity is not information flow; a delivered message is not necessarily consumed |

For the information layer, `delivered`, `made actor-visible`, `consumed by a decision`, and
`causally influential` are distinct. The default trace can assert the first three only when the
runtime records them. Causal influence requires an explicit intervention or attribution analysis
and is displayed as an inferred diagnostic, never inferred from mailbox membership alone.

Recommended encodings are stable across scenarios: position is never changed by a graph layout;
line width represents capacity or delivery probability, opacity represents uncertainty, animation
represents a realized packet, and color represents semantic class or state. Direction is shown with
arrowheads and moving dashes rather than color alone. A legend always states units and whether a
quantity is measured, replayed, inferred, or synthetic.

## Primary screen

The main screen is deliberately diagnostic rather than decorative:

- center: synchronized physical/radio/information layers with independent visibility and opacity;
- bottom: time scrubber with play, pause, single-step, run-until-event, 0.1x--100x speed and event
  bookmarks;
- right: selected-node or selected-link inspector showing observation availability, battery or
  budget, action, slow responsibility/role state, recurrent reset, message age, ACK/retry state,
  requested work and realized work;
- top: scenario, dataset, split, seed, algorithm/reference, simulated time and wall-clock speed;
- side charts: task quality, deadline failures, sensing/compute, logical payload, physical TX/RX,
  listening, latency, state occupancy, switching and recovery. Energy appears only for calibrated
  measurements, never for a proxy without a prominent label;
- compare mode: baseline and candidate replay the same source, topology, seed and intervention tape
  side by side with a shared playhead and a difference layer.

The UI reports five different notions of speed without conflating them: simulation pacing,
recorded-replay playback rate, simulator throughput in steps/s, task/network latency in simulated
time, and browser FPS/skipped display frames. Changing pacing or replay speed must not change the
logical result.

Two additions are especially important for an expert demonstration:

- a causal-information inspector explains exactly which observations and messages were available
  when a displayed decision was frozen; and
- an opportunity-gap view separates illegal/full-information ceiling, causal global diagnostic,
  paid finite-hop policy and local/static baseline without presenting privileged arms as deployable.

## Real execution and replay boundary

The simulator remains authoritative and emits one versioned event stream for both live execution
and recorded replay. The minimal future stream should cover:

- run/scenario metadata and coordinate units;
- immutable node positions plus sensing and radio graph snapshots;
- step/cut markers and simulation-clock progress;
- public node state and committed actions;
- packet request, hop attempt, loss/retry, delivery and consumption events;
- fault/interference intervention request and simulator acknowledgement;
- task prediction, evaluator-only truth, metric deltas and requested/realized/physical work; and
- terminal state and failure reason.

Every event needs a monotonic sequence number, simulation step/time, causal cut, entity IDs and
schema version. Keyframes permit seek and reconnect; deltas keep live traffic small. The recorder
stores the lossless stream. The display may coalesce intermediate frames under load, but it may not
drop simulator events from the recording or feed display timing back into scientific timing.

Controls are commands queued at an explicit future cut. The simulator validates and acknowledges
them before they take effect. A branch created by manually disabling a node or drawing a jammer
region becomes a new deterministic intervention run; it never mutates a retained reference run.

## Interaction and scenario import

The planned interactions are:

- disable, recover or degrade selected nodes;
- draw a bounded interference region or modify a selected modeled link;
- inspect a packet end to end, including paths attempted and the consumer that used it;
- pin nodes, messages or fault intervals and follow them through time;
- change only parameters explicitly exposed by the scenario, then restart or branch cleanly;
- export a replay, screenshot or short video with the scenario metadata embedded; and
- load a validated local dataset manifest through the existing adapter layer.

Dataset import does not accept an arbitrary table and guess semantics. An adapter must define
time, channel/node identity, units, missingness, split, coordinate provenance and optional link
evidence. If coordinates are unavailable, any synthesized placement is labeled as a counterfactual
layout and cannot be presented as a property of the source data.

Before starting a run, an import preflight previews time coverage, units, node/channel roster,
missingness and reset gaps, train/validation/test split, coordinate/link provenance, task/evaluator
compatibility and every rejection reason. A task-specific adapter is required until the generic
replay layer can represent the selected multi-channel objective without semantic loss.

For synthetic/debug fields, use one of three explicit models:

- a Gaussian random field with train-calibrated Matérn or squared-exponential covariance for metric
  spatial smoothness and controlled correlation length;
- Gaussian-process/kriging posterior mean and variance when uncertainty itself is the object being
  inspected and node count is small enough; or
- graph-signal interpolation when only a defensible graph, rather than metric coordinates, exists.

These are alternatives, not interchangeable labels. Parameters are fitted on training data and
validated against held-out variograms/covariance, marginal distributions, temporal spectra,
change-point statistics and task rankings. Synthetic fields remain debug/counterfactual evidence
unless native held-out behavior agrees.

## Recommended implementation

Start with one renderer rather than combining Cytoscape.js and Three.js prematurely:

- Python simulation service: a narrow adapter around existing simulator step/replay entry points;
- transport: WebSocket for live events and commands, plus an ordinary file/HTTP replay path;
- client: TypeScript/React with deck.gl layers for metric nodes, radio edges, contours/heatmaps,
  interference polygons and animated message paths;
- linked quantitative panels: Vega-Lite, driven by the same selected time/entity state; and
- optional later Cytoscape.js panel only when an abstract non-metric graph layout adds information.

deck.gl is the better first fit because layers compose in one coordinate system, support picking,
and cover contours, heatmaps and timestamped paths. Native browser WebSocket has no automatic
backpressure, so the service needs a bounded outbound queue, periodic keyframes and an explicit
"display skipped frames" counter. Simulation execution must never block on browser frame rate.

No frontend or server dependency enters the base Python environment until the trace prototype and
activation gate pass. The demo remains local by default; imported data is not uploaded elsewhere.

## Delivery stages and gates

| Stage | Deliverable | Exit criterion |
|---|---|---|
| D0 trace probe | Serialize a short existing run and replay it without a browser | Replayed event counts, order, cuts, ledger totals and final metrics equal the simulator result |
| D1 replay viewer | Physical layer, radio layer, information-flow layer, timeline and inspector | Every displayed packet/link/state can be traced to one recorded event; late/future data never backfills earlier cuts |
| D2 live control | Real simulator stepping, speed control, node/link/jammer interventions and recording | Live and recorded replay converge to the same terminal metrics; commands take effect only after acknowledgement at the declared cut |
| D3 dataset and comparison | Validated native/synthetic import plus synchronized baseline/candidate view | Same source/split/seed/intervention identity is enforced; provenance and modeled/measured badges are visible |
| D4 demonstration | Large-N level of detail, accessibility, story bookmarks and export | Smooth at the current confirmed target scale, recoverable after disconnect, and usable without hiding failures or assumptions |

Activation requires all of the following:

- a selected task with a positive held-out result or a scientifically valuable, stable diagnostic;
- a frozen physical/sensing/radio interpretation for that task;
- stable causal timing and requested/realized/physical accounting fields;
- deterministic replay for one candidate and one strong matched baseline; and
- `ACTIVE_RESEARCH_STATE.yaml` marks D0 as the highest-value current engineering task after those
  scientific conditions pass.

## Acceptance and non-goals

The demonstration is acceptable only if node/fault interventions change the real simulator result,
all packet animations come from transport events, displayed totals reconcile with retained metrics,
and a reviewer can reproduce a bookmarked scene from its dataset/split/config/seed. Visual frame
rate, visual appeal or a compelling hand-picked scenario does not constitute scientific evidence.

Initial non-goals are remote multi-user operation, deployment control, board flashing, calibrated
energy without measurement, arbitrary Python execution through imports, and a replacement for the
existing experiment index.

## Design references

- [OMNeT++ visualization manual](https://doc.omnetpp.org/omnetpp/manual/) motivates event-by-event,
  normal/fast execution, object inspection, message animation, event logs and recorded replay.
- [ns-3 packet animation metadata](https://www2.nsnam.org/docs/release/3.44/models/ns-3-model-library.pdf)
  illustrates simulator-authored packet metadata rather than frontend-invented motion.
- [deck.gl overview](https://deck.gl/docs), [picking](https://deck.gl/docs/developer-guide/interactivity),
  [TripsLayer](https://deck.gl/docs/api-reference/geo-layers/trips-layer), and
  [aggregation layers](https://deck.gl/docs/api-reference/aggregation-layers/overview) support the
  proposed shared-coordinate layer stack.
- [Vega-Lite](https://vega.github.io/vega-lite/docs/) provides compact linked interactive charts.
- [FastAPI WebSockets](https://fastapi.tiangolo.com/advanced/websockets/) and the
  [browser WebSocket limitations](https://developer.mozilla.org/en-US/docs/Web/API/WebSocket)
  inform the live transport and explicit backpressure design.
