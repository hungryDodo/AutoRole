# Architecture Registry And Coarse Search

`BlockRegistry` is the replaceable construction boundary for lightweight actor/trunk
experiments. The initial registry can instantiate:

- linear and configurable-depth MLP blocks;
- Conv1D and depthwise-separable Conv1D blocks;
- GRUCell-style recurrent state updates;
- masked mean/max aggregation;
- multiple independent output heads;
- residual wrapping for compatible vector blocks.

`ArchitectureSpec` also carries execution decisions that are not PyTorch layers, including
layerwise execution, communication rounds and whole-graph buffer reuse. This avoids pretending
that parameter count alone captures MCU feasibility.

`scripts/search_arch.py` supports deterministic grid, seeded random and largest-first coarse
selection over block family, width, depth, message dimension, head count and communication
rounds. It can filter on approximate parameters, MACs, and peak live int8 buffer bytes. All
three are only ranking estimates; build, boot, repeated inference,
Flash sections, peak SRAM, stack and latency remain the deployment acceptance gates.

First seeded search command:

```bash
uv run python scripts/search_arch.py \
  --config configs/continuous_role_smoke.yaml \
  --max-trials 12 --max-params 50000 --max-macs 100000 \
  --max-activation-bytes 2000 --strategy random --seed 31
```

The first sample covered all five trunk families, widths 8–64, message dimensions 4–16,
one/two heads and one to three communication rounds. Estimated sizes ranged from 744 to
14,848 parameters in the selected sample. These are exploration candidates, not a measured
Pareto frontier.
