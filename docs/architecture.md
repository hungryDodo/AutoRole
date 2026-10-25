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
research or historical replay; their presence does not make a route current. The active LOCATA
activity path is governed by `ACTIVE_RESEARCH_STATE.yaml`, uses
`configs/tasks/locata_native_activity.yaml`, and separates fit from evaluation in
`scripts/data/run_locata_linear_convergence.py` (including its `--head` selection). Evidence is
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

Host code provides dataset adapters, simulation, training, quantization, export, capacity checks,
and evidence validation. The nRF52840 firmware provides the shared local int8 runtime, bounded
mailbox, role schedule, UART relay protocol, and optional direct-radio build path.

Exported headers bind model dimensions and weights. The current integer contract uses signed Q7
weights/activations, int32 accumulation, explicit rounding, and saturation. Python and compiled
C++ golden tests cover this boundary; see `docs/integer_inference_contract.md`.

Build success, host simulation, and static accounting do not establish radio reliability,
latency, energy, or task quality. Those require separately retained measurements, all of which are
indexed in `EXPERIMENT_INDEX.jsonl`.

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
