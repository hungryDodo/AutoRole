# AutoRole specification

AutoRole-Tiny studies homogeneous nRF52840 sensor nodes that share one deployable local int8 model.
Node behavior may differ only through local observations, causal messages, resource state and
recurrent state; there are no per-node trainable weights.

A state is called a role only when persistence, specialization, behavioral causality and extra
system value all beat a parameter/compute/work-matched direct controller. Otherwise it is adaptive
resource control.

## Evidence contract

- Compare complete whole arms; never splice task quality from one arm with work from another.
- Keep requested logical work, realized logical work and retry-inclusive transport accounting
  separate. Logical battery credits are not calibrated energy.
- Preserve causal time cuts, full denominators, group-safe splits and fit/evaluation separation.
- Future-aware or free global views are diagnostics, not deployable evidence.
- A scientific result must bind its source/config bytes, commit, seeds, command and raw result in
  `EXPERIMENT_INDEX.jsonl`.

## Current technical boundary

The reusable core comprises the shared `PhysicalWorld`, causal episode, event transport,
persistent task/fault/resource tapes, real-data adapters, int8 export/runtime and nRF52840 host
tooling. Radio loss/timing remain synthetic unless a result explicitly binds physical hardware.

No current route supports a broad autonomous-role, cross-dataset-transfer, real-mesh energy-Pareto
or end-to-end deployment claim. Detailed historical outcomes live in the evidence index and raw
artifacts, not in startup prose.
