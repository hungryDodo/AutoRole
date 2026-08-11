# AutoRole-Tiny architecture

## Research goal

AutoRole-Tiny studies **single-genome role differentiation**: every node runs the same firmware, the same quantized local model, and starts from the same hidden state. Nodes differentiate only because their local observations, neighbor messages, link quality, and damage history differ.

## Runtime graph

The system separates two graphs:

- `G_radio(t)`: physical reachability. Many nodes in a small room may hear one another.
- `G_interact(t)`: algorithmic interaction graph. Only selected low-cost, reliable, local neighbors are used for learned message passing.

`G_interact(t)` is built by a kNN/radius/top-M-link-quality policy and stored as a neighbor table. Software-defined topology is recommended for early experiments because it is repeatable even when the physical radio channel is dense. Intel supports both coordinate graphs and measured-connectivity graphs; the default smoke graph is sparse coordinate kNN.

## Node-local update

Each node maintains:

```text
sensor reading x_i(t)
sensor mask s_i(t)
hidden state h_i(t)
mailbox B_i(t)
role r_i(t)
outgoing message u_i(t)
task belief y_i(t)
```

The shared AutoRole Cell executes:

```text
e_i = SensorEncoder(x_i, s_i)
z_j = MessageEncoder(msg_j, age_j, link_j, valid_j)
a_i = permutation_invariant_aggregate({z_j})
h_i' = StateUpdate(h_i, e_i, a_i)
r_i = RoleHead(h_i')
u_i = MessageHead(h_i', r_i)
y_i = TaskHead(h_i')
```

The graph is not a centralized runtime data structure. It is a mathematical abstraction for local interactions. Deployment copies the same local cell to every MCU.

Variable degree is represented with fixed-size mailbox slots plus `valid` masks. Neural
message aggregation must be permutation-invariant, using mean/max/sum or equivalent
DeepSets-style aggregation. It must not concatenate a variable number of neighbor messages.

All nodes share the same trainable parameters `theta`. Each node has its own hidden state
`h_i(t)`. During training the graph is unrolled centrally for efficiency; deployment fixes
`theta` and runs the same local cell on every MCU. Role differentiation emerges from local
observations, mailbox contents, message age, and hidden-state history, not from per-node
weights.

## Roles

Roles are not visualization labels. They control resources:

- `SLEEP`: no/rare sampling, no TX, stale state retained.
- `SENTINEL`: low-frequency guard mode.
- `SCOUT`: high-frequency sampling near likely event evidence.
- `RELAY`: longer RX window and message forwarding.
- `REPORTER`: stable task belief output.

The role table is in `configs/default.yaml` and mirrored in `firmware/nrf52840/src/roles.cpp`.

## Runtime channels

- Algorithm channel: neighbor messages measured in the paper.
- Debug telemetry channel: role/status logs, disabled in release experiments.
- Offline logs: ring-buffer or serial dumps after an experiment.

The paper must not count debug telemetry as algorithm communication.

## Deployment evidence vocabulary

Capacity-screen `G` and exact trained `G` are different artifacts. Capacity `G` is the deterministic
untrained shape probe (`269,311` parameters; `300,804` B linked Flash), whereas exact trained `G`
is the checkpoint-bound fold-0/seed-7 QAT artifact (`268,863` parameters; `300,416` B linked Flash
and `14,932` B static SRAM). A shape name alone must never transfer capacity, quality, parity,
latency, or energy evidence between them.

The current 20 ms board gate is per `AR1 STEP` inference call in each required mailbox phase: its
linear p95 must be strictly below 20 ms, with the configured stack minimum also satisfied.
`inference_stride` changes invocation cadence only; it neither multiplies nor relaxes that per-call
deadline.
