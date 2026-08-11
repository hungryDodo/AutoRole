# Methodology

## Why not pure WSN self-organization?

Classical WSN self-organization usually optimizes routing, cluster-head selection, duty cycling, or topology control. AutoRole-Tiny operates one level above that: learned task-level role differentiation for collective inference.

## Why GNN/message passing is the right abstraction

A message-passing GNN updates node states by exchanging messages along edges and applying permutation-invariant aggregation. AutoRole-Tiny implements the same abstraction physically: one message-passing round equals one wireless exchange window. The important differences from server-side GNNs are byte limits, stale messages, sleep nodes, and energy costs.

## Why NCA is the right design philosophy

Neural Cellular Automata contribute three mechanisms:

1. `single-genome`: all cells/nodes share the same update rule.
2. `hidden state`: each cell/node keeps internal memory.
3. `damage recovery`: train under random state/node/link corruption.

AutoRole-Tiny translates these mechanisms to MCU sensor swarms.

## Training pipeline

### Stage 1: centralized teacher

The teacher sees complete graph observations and produces an upper-bound event map/reconstruction.

### Stage 2: decentralized student

The student sees only local sensors and messages routed from actual graph neighbors. It strict-loads
no teacher weights; instead it freezes the structurally different teacher and trains with task plus
distillation losses. Its continuous latent interface is already present so later stages do not
change actor structure.

### Stage 3: role-gated student

Role gates are enabled. In the official `autorole` stage, the supervised objective is task loss,
optional frozen-teacher distillation loss, and a continuous-action budget loss. It does not include
energy, communication, role-smoothness, or damage losses.

### Stage 4: firmware-aligned QAT

The stage resolver explicitly disables quantization in stages 1--3 even when a deployment config
enters with QAT enabled. The resulting floating AutoRole checkpoint is strict-loaded and
fine-tuned through the Q0.7 forward contract used by the nRF52840 kernel. QAT uses validation-only
earliest-best checkpoint selection under a configured epoch cap; test is evaluated only after the
state is frozen. Exported integer/C++ parity remains a separate acceptance gate.

## Losses

```text
L = L_task
  + lambda_distill * L_teacher
  + lambda_role_budget * L_continuous_action_budget
```

`L_task` includes reconstruction, event-region detection, and derived localization losses depending on the experiment mode. The frozen-teacher term is zero when no teacher is configured.

Energy is instead charged by replay PPO through the realized action/event cost interface and its
dimensionless coefficient; scheduled gate values and realized work remain distinct there.

## CTDE/MARL path

Supervised distillation is the reproducible warm start, not the final algorithm restriction. The
first CTDE candidate is recurrent MAPPO with a shared local actor and a training-only
permutation-invariant global critic. IPPO, no-role RMAPPO and legacy discrete-role methods are
required controls. The selection remains evidence-driven rather than assuming one MARL algorithm
is universally best.
