# RA Integration Record — 2026-07-30

## Discovery

No local or remote ref is literally named `RA`. After `git fetch --all --prune`, the only
branches ahead of `origin/main` were:

- `origin/yuanhao-telemetry-test`: four commits ahead.
- `origin/yuanhao/large-model-power-profile`: the same four commits plus one.

Both start at `e30adac`, so the latter is the complete candidate chain. Original `main` is
preserved at `backup/pre-ra-integration-20260730`; integration work occurs on
`integration/ra-20260730`.

## Functional Classification

| Commit | Classification | Integration decision |
| --- | --- | --- |
| `6cfe92e` initial UART boot marker | Adapt then retain | Do not cherry-pick a one-off marker; replace it with the versioned structured boot/relay protocol. |
| `363f0ff` periodic sensor telemetry | Adapt then retain | Preserve low-rate observability inside structured telemetry, including node, sequence, latent/action and task fields. |
| `58b0767` power-test rewrite of `main.cpp` | Discard/rewrite | It removes the sensor/inference/radio/scheduler threads and replaces the normal runtime with a blocking discrete-role loop. |
| `fd7bada` independent power profiler | Directly retain | Cherry-picked as `fdb3111`; it isolates profiling from the main runtime and passed 11 related tests. |
| `c426411` fixed-role low-power images | Retain with adaptation | Cherry-picked as `f30d619`; fixed-role/UART-off support passed 11 related tests. Board naming and output paths are adapted locally. |

## Verification Boundary

The two retained commits have Python/static C++ evidence. A real Zephyr build and hardware
power measurement remain separate acceptance gates; no energy claim is made from source
inspection. The normal firmware entry point remains the four-thread Zephyr runtime.
