# Model, Quantization, And MCU Memory Research

## Decision Summary

The next deployable baseline should remain a shared, small vector model: separate sensor and
message encoders, masked mean/max aggregation, a residual recurrent state update, and separate
continuous-role/message/task heads. This matches the present low-dimensional sensor input and
the decentralized execution boundary. It is not a commitment to one final MARL algorithm.

Priorities for the next measured search are:

1. CMSIS-NN Q7 dot products with bounded output tiling.
2. Shared trunk plus small role-conditioned adapters or heads and conditional execution.
3. Width/state/message/round scheduling under latency, Flash, live SRAM, stack, and task-quality
   constraints.
4. Depthwise Conv1D only when the observation contains an explicit temporal window; otherwise
   a recurrent state update avoids retaining a full window.

Large dense width and multiple complete weight banks remain useful capacity baselines, not the
preferred design. Conv1D, depthwise Conv1D, recurrent, aggregation, multi-head, residual, and
buffer-reuse candidates remain replaceable through the architecture registry.

## Why This Structure

The nRF52840 provides 1 MiB Flash and 256 KiB RAM, but those totals are shared with code,
Zephyr state, thread stacks, queues, mailboxes, radio buffers, activations, and scratch—not just
weights. See the [Nordic nRF52840 product specification](https://docs.nordicsemi.com/r/bundle/ps_nrf52840/page/keyfeatures_html5.html).

For this model family, dense matrix-vector multiplication dominates the measured width-128
runtime. CMSIS-NN is designed for quantized neural-network kernels on Cortex-M processors and
targets the TensorFlow Lite Micro int8/int16 quantization conventions. The project deliberately
uses its s8-to-s32 matrix primitive and retains AutoRole's explicit Q7 bias, rounding, activation,
and saturation steps, rather than silently changing the numeric contract. See the
[CMSIS-NN documentation](https://arm-software.github.io/CMSIS-NN/latest/index.html).

MCUNet's useful lesson is joint model/runtime search under the device's actual constraints, not
blindly maximizing parameter count. MCUNetV2's patch inference shows that scheduling can trade
compute for lower peak activation memory. Those ideas motivate measured buffer reuse and tiling,
but the current vector MLP has small activations and Flash-resident dense weights; spatial patch
inference is not automatically useful here. See the
[MCUNet paper](https://papers.nips.cc/paper/2020/file/86c51678350f656dcc7f490a43946ee5-Paper.pdf)
and [MCUNetV2 paper](https://arxiv.org/abs/2110.15352).

## FP16 Training And INT8 Execution

The repository's training path was FP32 before this iteration; it was not already training in
FP16. Host AMP FP16 is now an explicit optional acceleration policy (`training.precision:
amp_fp16`) with an FP32 CPU fallback. AMP is not the conversion bridge to firmware: it changes
host arithmetic during training while optimizers still maintain floating-point parameters.
See [PyTorch automatic mixed precision](https://docs.pytorch.org/docs/stable/amp.html).

The deployment bridge is the new `qat_q7` mode. It fake-quantizes weights, bias, activations,
mailbox statistics, residual saturation, role conditioning, message output, and task output
according to the firmware's signed Q0.7 contract. Parameters remain differentiable through
straight-through estimators. A trained QAT checkpoint cannot be exported until three recurrent
steps match the Python integer reference exactly. PyTorch's general QAT workflow likewise uses
fake quantization during training followed by conversion; AutoRole uses a custom Q7 graph because
the active hand-written MCU contract is more specific than a generic backend configuration. See
[PyTorch QAT workflows](https://docs.pytorch.org/ao/stable/workflows/qat.html).

This closes the numeric plumbing gap; it does **not** yet prove recovered task accuracy. The next
quality experiment must train float and QAT models from identical seeds on the same real/synthetic
splits, then compare float, fake-Q7, exported integer-reference, and real-board outputs.

## Measured Width-128 Kernel And Tile Experiment

All rows use the same deterministic 202,295-byte width-128 model on real node 0. Cycle frequency
is the firmware-reported 32,768 Hz. Scalar and full-scratch CMSIS used a 2,048 B inference stack;
the safe tiled candidate uses 2,560 B after runtime high-water exposed inadequate headroom.

| kernel | output tile | Flash B | static SRAM B | int32 scratch B | no-neighbor cycles | latency | inference stack free |
|---|---:|---:|---:|---:|---:|---:|---:|
| scalar Q7 | n/a | 229,560 | 14,352 | 0 | 873–874 | 26.64 ms | 320 B / 2,048 B |
| CMSIS s8→s32 | full layer | 232,024 | 15,376 | 1,024 | 365–366 | 11.15 ms | 168 B / 2,048 B |
| CMSIS s8→s32 | 16 rows | 232,068 | 14,928 | 64 | 395–397 | 12.09 ms | 664 B / 2,560 B |

The 16-row tile is the current safer width-128 candidate. It is 2.20× faster than scalar,
adds about 2.5 KiB Flash, keeps 664 B measured inference-stack headroom, and passes real
three-board message traffic. Its first three reset inference states, role/action values, task
outputs, and payloads are bit-exact with scalar and full-scratch CMSIS; only cycle counts differ.

The experiment also defines the limit of the current memory claim:

- Output tiling bounds the reusable int32 scratch independently of model width.
- It does not reduce total dense-weight Flash; weights are already read directly from Flash.
- Layerwise reuse and temporal Conv/chunk experiments may lower peak activation memory for future
  windowed models, but have not yet been shown to improve task quality or energy.
- Zephyr's ELF sections, static objects, compiler stack files, and `AR1 MEM` runtime high-water are
  all required. Zephyr documents footprint analysis and linker-map tooling in its
  [footprint guide](https://docs.zephyrproject.org/latest/develop/optimizations/footprint.html)
  and [optimization tools guide](https://docs.zephyrproject.org/latest/develop/optimizations/tools.html).

## Interpreting The Capacity Results

“20-second scheduling candidate” was an imprecise phrase. The active firmware base period is
**20 milliseconds**. A candidate first has to finish raw inference within that period, then leave
measured margin for scheduling jitter, mailbox aggregation, radio work, and the role-selected duty
cycle. The tiled width-128 result passes only the raw-inference screen; a full end-to-end 20 ms
radio schedule is still an acceptance test.

Width 289 is a **capacity upper bound**: it is the largest point on one coupled-width axis that
linked, flashed, booted, and repeated inference before width 290 overflowed Flash. Its 158.13 ms
mean latency misses the 20 ms target and its weights are untrained. Therefore it is neither the
best model nor a task-quality result.

Substantial search room remains: narrower/deeper versus wider/shallower trunks, state/message
dimensions, communication rounds, aggregation, conditional heads/adapters, QAT, CMSIS tile size,
and runtime scheduling. The retained result must be a measured resource–quality Pareto set, not
the single model with the most parameters.

## Reproducible Commands

```bash
uv run python scripts/train_stage3_roles.py --config configs/qat_q7_smoke.yaml --epochs 1
uv run python scripts/export_int8.py --config configs/qat_q7_smoke.yaml \
  --checkpoint outputs/stage3_roles.pt --out /tmp/weights_autorole.h

uv run python scripts/search_arch.py --config configs/default.yaml --max-trials 12 \
  --max-params 50000 --max-macs 100000 --max-activation-bytes 2000 --seed 31

uv run python scripts/hardware/search_capacity.py --widths 128 --cmsis-nn \
  --cmsis-output-tile 16
```
