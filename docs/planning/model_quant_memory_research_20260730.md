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
targets the TensorFlow Lite Micro int8/int16 quantization conventions. Its repository contains
portable C, Cortex-M DSP, MVE and int4-weight variants. AutoRole deliberately uses the s8-to-s32
matrix primitive and retains its explicit Q7 bias, rounding, activation and saturation steps,
rather than silently changing the numeric contract. See the official
[CMSIS-NN repository](https://github.com/ARM-software/CMSIS-NN).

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

`scripts/compare_quantization.py` now runs that matched bridge. In the first seeded synthetic
experiment (70 float epochs followed by 100 QAT epochs at `3e-4`), validation results were:

| path | accuracy | cross-entropy loss |
|---|---:|---:|
| float | 0.969828 | 0.093225 |
| PTQ Q7 before QAT | 0.935345 | 0.235195 |
| QAT Q7 | 0.969828 | 0.187800 |
| exported Python integer reference | 0.969828 | 0.187800 |

QAT recovered 100% of the observed accuracy gap and 33.4% of the loss gap. Fake-Q7 logits and
the exported integer evaluator matched at 0 LSB. This proves the training/export integer loop and
shows loss recovery is possible; it is still a synthetic smoke, not evidence of no loss on real
tasks. The remaining precision work is real-dataset repeated seeds, learned/calibrated affine
scales where warranted, range regularization, class balance, and real-board task parity.

## Measured Width-128 Kernel And Tile Experiment

All rows use the same deterministic 202,295-byte width-128 model on real node 0. Cycle frequency
is the firmware-reported 32,768 Hz. The final sweep uses a 2,560 B inference stack. Results are
means from repeated no-neighbor inference after boot; the original scalar row is retained as the
unoptimized reference.

| kernel | output tile | Flash B | static SRAM B | scratch B | cycles | latency | inference stack free |
|---|---:|---:|---:|---:|---:|---:|---:|
| scalar Q7 | n/a | 229,560 | 14,352 | 0 | 873–874 | 26.64 ms | 320 B / 2,048 B |
| direct Cortex-M4 SMLAD | n/a | 229,808 | 14,864 | 0 | 735–737 | 22.46 ms | 800 B / 2,560 B |
| CMSIS s8→s32 | 4 rows | 232,208 | 14,864 | 16 | 582.50 | 17.78 ms | about 664 B / 2,560 B |
| CMSIS s8→s32 | 16 rows | 232,208 | 14,928 | 64 | 441.25 | 13.47 ms | about 664 B / 2,560 B |
| CMSIS s8→s32 | 64 rows | 232,208 | 15,120 | 256 | 406.50 | 12.41 ms | about 664 B / 2,560 B |
| CMSIS s8→s32 | 256 rows | 232,160 | 15,888 | 1,024 | 398.75 | 12.17 ms | 680 B / 2,560 B |

The latency-only optimum among tested tiles is the 256-row/full-output call. The selected default
is 64 rows: it is only 1.9% slower while reducing visible accumulator scratch by 75%. A 4-row tile
still meets the raw 20 ms screen but pays heavy repeated-call/input-packing overhead. The direct
SMLAD kernel is bit-exact and zero-scratch, 16% faster than scalar, but does not meet 20 ms.
Reset state, role/action, task and message outputs were bit-exact across all kernels; only cycles
differed.

Source inspection explains the trend. The pinned Cortex-M4 CMSIS implementation consumes 8/4
input chunks with packed reads and `SMLAD`; every AutoRole output tile invokes it again, so very
small tiles repeat setup. TinyEngine's useful mechanisms are whole-graph tensor lifetimes,
FirstFit buffer allocation, in-place depthwise convolution, operator fusion and patch inference,
as documented in its official [TinyEngine repository](https://github.com/mit-han-lab/tinyengine).
The current vector cell keeps const weights in memory-mapped Flash and reuses layer buffers, so
model size already exceeds peak SRAM without copying the full model into RAM. CMSIS output tiling
bounds accumulator scratch; a separate explicit Flash-to-RAM weight-staging experiment is still
needed to determine whether block copies improve latency/energy enough to justify their SRAM and
copy overhead. Patch/window tiling becomes especially relevant when a temporal Conv1D candidate
introduces a large live feature map.

The experiment also defines the limit of the current memory claim:

- Output tiling bounds the reusable int32 scratch independently of model width.
- Flash-resident weights plus bounded working buffers let parameter storage approach the safe
  Flash limit while SRAM tracks the current layer/tile, activations, OS, radio and stacks.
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

Width 289 was the first **one-axis** capacity bound: it was the largest point where hidden,
sensor-embed and message-embed widths were forced equal. It was never a global model maximum.

The search now varies hidden, sensor-embed, message-embed and message dimensions independently.
Eight actual direct-DSP Zephyr links around 1.019 M parameters first found
`h=384,se=256,me=96,m=8`: 1,020,535 parameter/bias bytes, 1,048,080 B Flash (99.953%), and
17,168 B static SRAM. That image ran on node 0 at 3,987–3,990 cycles (about 121.7 ms).

For the strict “most Flash available to weights” question, the edge was repeated with the smaller
scalar kernel. `h=384,se=256,me=96,m=9` contains 1,021,021 parameter/bias bytes and links at
1,048,492 B Flash (99.992%, 84 B free). Adjacent `m=10` overflows by 404 B.
The `m=9` image ran on node 0 at mostly 4,748–4,797 cycles (about 144.9–146.4 ms, with one
5,030-cycle sample) and retained 1,472 B of its 4,608 B inference stack. One boot was seen in the
immediate debugger-reset window; the following approximately 92 seconds ran continuously without
another reset. This is a short model-only stability smoke—the mismatched 9-byte messages were not
used with the 8-byte baseline peers—not the best latency or task model.

Substantial search room remains: depth, operation type, narrower/deeper versus wider/shallower
trunks, conditional heads/adapters, activation lifetime scheduling, communication rounds and task
quality. The memory objective is to maximize safe Flash weight occupancy while minimizing the
live SRAM working set through lifetime scheduling, reuse and tiling. Near-full Flash also needs an
explicit reserve for MCUboot/OTA, settings and future radio code, so the 99.992% image is a boundary
probe rather than a release layout. The retained result must be a measured resource–quality Pareto
set, not the single model with the most parameters.

## Reproducible Commands

```bash
uv run python scripts/train_stage3_roles.py --config configs/qat_q7_smoke.yaml --epochs 1
uv run python scripts/export_int8.py --config configs/qat_q7_smoke.yaml \
  --checkpoint outputs/stage3_roles.pt --out /tmp/weights_autorole.h

uv run python scripts/search_arch.py --config configs/default.yaml --max-trials 12 \
  --max-params 50000 --max-macs 100000 --max-activation-bytes 2000 --seed 31

uv run python scripts/hardware/search_capacity.py --widths 128 --cmsis-nn \
  --cmsis-output-tile 64
uv run python scripts/hardware/search_capacity.py --multiaxis-trials 8 \
  --target-params 1019000 --direct-dsp --seed 31
uv run python scripts/hardware/search_capacity.py \
  --shape h=384,se=256,me=96,m=9 \
  --shape h=384,se=256,me=96,m=10 --no-stop-on-failure
uv run python scripts/compare_quantization.py --float-epochs 70 --qat-epochs 100 \
  --qat-learning-rate 3e-4
```
