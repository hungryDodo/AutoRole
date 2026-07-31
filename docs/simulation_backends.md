# Simulation And Network Backends

`AutoRoleParallelEnv` follows PettingZoo parallel reset/step semantics without making
PettingZoo a required dependency. Each actor observation contains only local sensor/mask and
fixed-slot mailbox state. Coordinates, global targets and physical topology remain on the
environment/teacher/critic side.

The constructor separates:

- data generation through `batch_factory`;
- physical topology from the policy-selected communication topology;
- message/fault behavior through `NetworkBackend`;
- runtime resource penalties through `HardwareCostModel`;
- network traces through a `TraceSink` callback.

`InMemoryNetworkBackend` is the first backend. It supports seeded loss, fixed-step delay,
disconnect/recovery and per-message traces. Its send call also consumes role-derived sender,
receiver and payload-length masks. `DutyCycleScheduler` converts continuous gates to deterministic
execution: 1 runs every step, 0 never runs and 0.5 runs every second step. The gates now change the
next sensor mask, cached compute output, transmit/listen decisions, payload width and task output;
they are no longer cost-only annotations.

Five repeatable graph generators are available: line, star, ring, mesh and seeded connected
random. Synthetic coordinates report provenance as `seeded_virtual:<seed>` and are not exposed
to the decentralized actor.

Single-point time series may be expanded into causal lag/filter/augmentation views, but those
views are never labelled physical nodes. `G_event`, any virtual spatial graph, and the policy
message graph remain separate. Training across graph seeds is domain randomization. Without an
assumption that training and real graphs are sampled from the same declared family, it does not
prove convergence to an unknown real topology. Report held-out topology families, cross-graph
regret, worst quantiles and confidence intervals instead of only an average random seed.

Run all five topologies with delay, loss, disconnect and recovery:

```bash
uv run python scripts/run_parallel_env.py --topology all --nodes 5 --steps 4 --seed 23
```

The output is one JSON summary per topology, including connectivity and trace event counts.

## Measured backend choice

The initial transport-only audit measured about 57,884 step/s at 5 nodes, 4,865 step/s at 64 nodes
and 1,229 step/s at 256 nodes. After adding gate masks, payload truncation and validation, the
checked-in benchmark measured 34,889, 3,533 and 909 step/s respectively on the current RTX 3050
host. A minimal batched PyTorch ring kernel measured 9.09 million environment-step/s on CUDA at
batch 1024 x 64 nodes in the checked-in run. These are microbenchmarks with different semantics;
re-run locally rather than treating machine-specific numbers as permanent:

```bash
uv run python scripts/benchmark_sim_backend.py --dry-run
uv run python scripts/benchmark_sim_backend.py --nodes 5 64 256 \
  --transport-steps 5000 --tensor-nodes 64 --tensor-iterations 500 \
  --batch-size 1024 --device cuda
```

An isolated official `ns3==3.44.post0` wheel experiment ran a five-node IEEE 802.15.4 ring with
5/5 receives and 5/5 successful ACK confirmations. Process startup plus cppyy/JIT took about
5.24 s and peaked near 649 MiB RSS. An official Renode 1.16.1 Zephyr nRF52840 two-node BLE test
also passed boot, scan, connect, subscribe and notification assertions, but a complete process took
about 4.54 s and 329 MiB RSS. These results select layers, not a single universal simulator:

1. Batched PyTorch transport is the CTDE/MARL training inner loop.
2. The detailed event backend provides microsecond queues, deadlines, per-node airtime,
   two-state burst loss, ACK/retry and disconnect/recovery for acceptance tests.
3. Canonical trace replay connects host simulation, board telemetry, PPK2 digital/current samples,
   ns-3 and Renode without putting those processes inside every policy step.
4. ns-3 evaluates fixed candidates only when CSMA/CA, collision/interference, ACK/backoff,
   packet airtime, association or 6LoWPAN changes the conclusion.
5. Renode checks Zephyr/radio API and packet-flow correctness in CI/nightly runs; it is not a PHY,
   timing or power oracle.
6. Five boards and PPK2 provide the final calibration and acceptance layer.

## Detailed event acceptance smoke

`DetailedEventNetworkBackend` consumes timestamped byte packets independently of the batched
training API. It serializes transactions sharing a half-duplex node radio, computes airtime from
wire bytes and bitrate, requires a reverse directed link for ACK, suppresses duplicate delivery
after an ACK loss, and retains both first-receive and final-confirmation times. The seeded
two-state loss process is independent per directed link.

Every record carries `schema=autorole.network`, `schema_version=1`, backend/run/seed provenance,
a stable scenario hash, monotonic event ID and integer `time_us`. Packet records add endpoint,
payload-size/hash, attempt, deadline, loss-state and completion fields where relevant. This is the
common JSONL seam for later ns-3, Renode, relay and PPK2 converters; it is not yet a trace-replay
implementation.

```bash
uv run --frozen python scripts/run_event_network.py --nodes 5 --dry-run
uv run --frozen python scripts/run_event_network.py --nodes 5 --topology ring \
  --rounds 3 --seed 23 --trace-jsonl /tmp/autorole-event-trace.jsonl
```

The backend is a transaction/queue acceptance model, not a PHY simulator: it intentionally does
not claim CSMA/CA collisions, capture, RSSI/LQI, calibrated latency or energy. Policies remain in
the fast backend; selected frozen candidates can be re-evaluated here and then in ns-3/hardware.

Stock ns-3 has no mainline BLE model and its LR-WPAN path lacks a radio-energy model/sleep state,
so it cannot replace PPK2 energy. The relevant primary references are the
[ns-3 LR-WPAN model](https://www.nsnam.org/docs/models/html/lr-wpan.html),
[ns-3 energy framework](https://www.nsnam.org/docs/models/html/energy.html),
[Renode wireless abstraction](https://renode.readthedocs.io/en/latest/networking/wireless.html),
and [PettingZoo parallel contract](https://pettingzoo.farama.org/main/api/parallel/).
