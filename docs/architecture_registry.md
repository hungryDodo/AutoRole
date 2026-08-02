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

The retained export-compatible comparison uses genuinely float parents, a 24-epoch QAT upper
bound, and validation-only earliest-best checkpoint selection across three time folds and seeds
7/13/23. Baseline/wide validation AUPRC is `0.986483 +/- 0.012140` /
`0.997088 +/- 0.002168`. Their pooled validation-median checkpoints are both fold 2 / seed 7 and
pass QAT/integer parity. With CMSIS-NN tile 16 and message batch 2, the 3,799-parameter baseline
uses 35,236 B Flash, 14,092 B static SRAM and 340 B estimated scratch; the 99,799-parameter wide
cell uses 131,268 B, 14,540 B and 692 B. Scalar/direct wide builds use 128,748/128,832 B Flash,
14,348 B SRAM and 500 B scratch. Baseline and wide are therefore resource-quality Pareto points:
the former minimizes resources, while the latter buys about 0.0106 mean validation AUPRC. This is
not a global architecture optimum; the deleted deep-3/deep-4 final-only runs require the same
validation-selection protocol before they can re-enter the comparison.

The optional two-row CMSIS message encoder batches a full six-neighbor mailbox in six matrix calls
instead of twelve. The current wide CMSIS-plus-batch-2 image is 2,520 B larger in Flash and uses
192 B more static SRAM/scratch than scalar, but that aggregate delta does not isolate batching from
the other CMSIS kernels. A same-board, same-model four-neighbor batch-1/batch-2 A/B with the 64 MHz
timing source subsequently reduced median inference from 35,358.5 to 33,378.5 cycles (5.60%) while
adding 320 B whole-firmware static SRAM and 288 B reported scratch. It is a measured latency point,
not an energy result. The Cortex-M4 kernel shares RHS only across pairs of LHS rows; for six
neighbors, batch sizes 1/2/3/4/6 require 6/3/4/3/3 RHS traversals, so batches above two are not
assumed to provide unlimited reuse.
