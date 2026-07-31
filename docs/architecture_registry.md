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

## Measured screening profile

`scripts/profile_operators.py` now instantiates and times every registered block on the host while
also reporting exact parameter/MAC counts and a bounded int8 live-buffer estimate. The width-32,
sequence-16 CPU results on this workstation were:

| block | parameters | MAC/sample | int8 live B | host FP32 us/sample |
|---|---:|---:|---:|---:|
| linear | 1,056 | 1,024 | 64 | 0.217 |
| MLP depth 2 | 2,112 | 2,048 | 96 | 0.548 |
| MLP depth 4 | 4,224 | 4,096 | 96 | 2.296 |
| Conv1D k3 | 3,104 | 49,152 | 1,024 | 2.690 |
| depthwise-separable Conv1D k3 | 1,184 | 17,920 | 1,024 | 5.937 |
| GRU | 6,336 | 6,144 | 96 | 1.902 |

Depthwise Conv reduces parameters and MACs relative to dense Conv, but PyTorch CPU latency was
worse in this small shape. CUDA timings were launch-overhead dominated. Neither timing is MCU or
int8 evidence; Conv/GRU candidates still need exportable kernels and real-board task/cycle tests.

Four export-compatible MLP cells were also linked with CMSIS-NN under the same two-channel PM
contract. The 3,799-parameter baseline used 34,056 B Flash, 14,156 B static SRAM and an estimated
436 B inference scratch. Three approximately 99k-parameter shapes covered depth 2/3/4 and linked
at 129,576--130,200 B Flash, 14,540--14,604 B static SRAM and 756--828 B estimated scratch.
In the matched three-seed short QAT screen, the baseline validation AUPRC was 0.99962 versus
0.87173/0.90838/0.88456 for wide-d2/deep-d3/deep-d4, so the baseline is the only whole-frontier
quality/resource point. Within the roughly 100k group, deep-d4 dominates wide-d2 and deep-d3 trades
better quality for slightly more resources. This is a saturated-task, short-training result rather
than a global architecture optimum; a successful link alone is not a Pareto result.

The optional two-row CMSIS message encoder batches a full six-neighbor mailbox in six matrix calls
instead of twelve. At the baseline shape it adds 48 B Flash, 64 B static SRAM and 96 B estimated
scratch in the original build estimate. A same-board, same-model four-neighbor A/B with the 64 MHz
timing source subsequently reduced median inference from 35,358.5 to 33,378.5 cycles (5.60%) while
adding 320 B whole-firmware static SRAM and 288 B reported scratch. It is a measured latency point,
not an energy result. The Cortex-M4 kernel shares RHS only across pairs of LHS rows; for six
neighbors, batch sizes 1/2/3/4/6 require 6/3/4/3/3 RHS traversals, so batches above two are not
assumed to provide unlimited reuse.
