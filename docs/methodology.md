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

The student sees only local sensors and neighbor messages. It is trained with task loss and optional teacher distillation.

### Stage 3: role-gated student

Role gates are enabled. The model is trained with task, distillation, energy, communication, role-budget, role-smoothness, and damage losses.

## Losses

```text
L = L_task
  + lambda_distill * L_teacher
  + lambda_energy * L_energy
  + lambda_comm * L_comm
  + lambda_role * L_role
  + lambda_damage * L_damage
```

`L_task` includes reconstruction, event-region detection, and derived localization losses depending on the experiment mode.

## Not RL in the first paper

Roles behave like actions, but they are differentiable resource gates and finite-state scheduling choices. Since the first paper focuses on fixed sensor nodes, supervised/self-supervised graph unrolling is simpler and more controllable than reinforcement learning.
