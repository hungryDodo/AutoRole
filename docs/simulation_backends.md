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
disconnect/recovery and per-message traces. An ns-3, Renode, or direct-radio backend can
implement the same `send`, `deliver`, `disconnect`, and `recover` methods or consume the trace
events. No heavy simulator is required for the current closure.

Five repeatable graph generators are available: line, star, ring, mesh and seeded connected
random. Synthetic coordinates report provenance as `seeded_virtual:<seed>` and are not exposed
to the decentralized actor.

Run all five topologies with delay, loss, disconnect and recovery:

```bash
uv run python scripts/run_parallel_env.py --topology all --nodes 5 --steps 4 --seed 23
```

The output is one JSON summary per topology, including connectivity and trace event counts.
