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

## Exploratory Deployable Quality/Resource Pareto

The current matched deployable screen uses the two-channel Indoor Fire PM fold, CMSIS-NN output
tile 16, message batch 1, and three seeds (`7`, `13`, `23`). Every float stage ran for one epoch,
QAT ran for eight epochs, and each run was capped at 512 steps. Selection uses mean QAT validation
AUPRC; test data is excluded from selection. For each shape, the validation-median QAT seed was
exported through the integer parity gate and linked into Zephyr. The resource row therefore refers
to the exact evaluated QAT checkpoint, not a deterministic untrained shape-only weight header.
The auditable report is
`runs/architecture/_exploratory/pm_deployable_contract_v2/report.json` (SHA-256
`cedae41bb6a0ab9a212c5eed523d1c71452391e5ccf9c144b7fd901908bc3fbc`).

| candidate | shape `(h,se,me,m,d)` | int8 parameter B | linked Flash B | whole-firmware static SRAM B | estimated inference scratch B | full six-neighbor MAC | QAT validation AUPRC mean +/- std | QAT test AUPRC mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| baseline d2 | `16,16,16,8,2` | 3,799 | 35,204 | 13,964 | 244 | 5,912 | 0.635052 +/- 0.198624 | 0.673358 |
| wide d2 | `112,96,32,8,2` | 99,799 | 131,236 | 14,412 | 564 | 106,232 | 0.925767 +/- 0.062704 | 0.850016 |
| deep d3 | `104,16,16,8,3` | 99,895 | 131,364 | 14,476 | 636 | 101,536 | 0.521599 +/- 0.218064 | 0.641431 |
| deep-narrow d4 | `80,64,16,8,4` | 99,255 | 130,740 | 14,348 | 564 | 100,760 | 0.528947 +/- 0.228456 | 0.564873 |

Static SRAM in this table includes Zephyr, all thread reservations, queues, mailbox/radio state,
model state, activations, scratch, and linker padding. It is not model-only SRAM. Inspection of
the linked ELFs places the exported `static const int8_t` weights in the `0x000...` Flash address
range and the activation workspace, accumulator, and recurrent state in the `0x200...` SRAM
range. The approximately 99k-parameter images therefore use about 99 kB of Flash-resident int8
weights while model state plus scratch remains below 1 kB; no complete weight bank is copied into
RAM before inference.

Under the recorded objective--maximize validation AUPRC while minimizing linked Flash, MACs, and
estimated scratch--baseline and wide-d2 form the measured Pareto set. Baseline minimizes every
resource axis; wide-d2 supplies substantially higher causal validation AUPRC. Deep-3 and deep-4
have high seed variance and are dominated in this screen. This is a short exploratory result, not
a general claim that either retained point is globally optimal.

The large correction is an evaluation-contract result, not new training. The earlier capped
classifier evaluator sampled widely spaced class-balanced timestamps; the recurrent actor reset
state on each gap, so the reported values did not describe a causal recurrent window. All retained
evaluations now use `causal_recurrent_evaluation_v2`, select one contiguous window containing both
classes, and bind evaluation/checkpoint hashes in the run manifest. Cross-fold results additionally
show that current Q7 training can collapse even when integer parity is exact, so the next comparison
must include longer/range-regularized QAT or a new affine int8 contract selected on validation.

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
small tiles repeat setup. The official Cortex-M4 DSP path of
[`arm_nn_mat_mult_nt_t_s8_s32`](https://github.com/ARM-software/CMSIS-NN/blob/main/Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8_s32.c)
also pairs two LHS rows while sharing each RHS value between two accumulators. It resets the RHS
pointer for the next pair, so reuse is pairwise rather than unlimited for an arbitrary row batch.

The transferable runtime mechanisms are deliberately narrower than importing a complete engine:

- Keep CMSIS-NN's packed M4 dot products and two-row message batching for the present dense cell.
  For a future temporal Conv1D, first test its partial-im2col/1xN and optimized depthwise paths with
  an explicit causal ring buffer.
- Generalize the current static-union lifetime reuse into TinyEngine-style whole-graph lifetimes
  and FirstFit allocation only when the deployable graph gains temporal blocks or conditional
  branches. TinyEngine's scheduler separately accounts for weights, activations, kernel buffers,
  and runtime storage; its in-place depthwise aliasing is useful only after an int8 depthwise
  backend and alias-safety golden test exist. See the official
  [TinyEngine repository](https://github.com/mit-han-lab/tinyengine) and
  [memory scheduler](https://github.com/mit-han-lab/tinyengine/blob/main/code_generator/GeneralMemoryScheduler.py).
- Treat MCUNetV2 patch inference as conditional. It reduces early, spatially large activation
  peaks by recomputing overlapping halos; the current vector cell has sub-kilobyte model working
  SRAM and Flash-dominated capacity, so patching it would not create additional weight Flash.
- Do not assume a Flash-to-RAM dense weight copy is beneficial. A weight used by one vector would
  incur a Flash read, RAM write, and RAM reread; benchmark staging only when the same tile is reused
  across multiple LHS rows or cycles and count the copy in latency and energy.

The current vector cell keeps const weights in memory-mapped Flash and reuses layer buffers, so
model size already exceeds peak SRAM without copying the full model into RAM. CMSIS output tiling
bounds accumulator scratch; it partitions output rows, not weight storage, and cannot make more
uncompressed int8 weights fit than the remaining physical Flash. Patch/window tiling becomes
relevant only when a temporal candidate introduces a large live feature map.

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

## Five-Board Model Profile And Message-Batch A/B

The five boards were deliberately loaded with different deployable images: node 0 baseline d2
batch 1, node 1 wide d2, node 2 deep d3, node 3 deep-narrow d4, and node 4 baseline d2 batch 2.
All used CMSIS-NN tile 64 and a 1,536 B inference stack. In the full-mesh trace all five nodes
produced STEP/TX/RX/MEM telemetry and all 252 scheduled USB-relay deliveries were acknowledged.
This is real MCU execution and USB/UART relay evidence, not direct-radio evidence.

The retained linked ELFs give the following resources. Node 0's row is the later high-resolution
profiling rebuild; nodes 1--4 are the retained heterogeneous-deployment builds. The latency column
uses the earlier common 32,768 Hz timing source and only four-valid-neighbor samples from
`artifacts/hardware/20260731/model-shape-mesh-profile.jsonl`, so one tick is about 30.52 us and the
sample counts are explicitly shown.

| node | model / message batch | linked Flash B | whole-firmware static SRAM B | four-neighbor ticks, mean | latency | samples | minimum inference-stack free | minimum free across worker stacks |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | baseline d2 / 1 | 35,456 | 14,156 | 18.286 | 0.558 ms | 7 | 1,048 B | 432 B |
| 1 | wide d2 / 1 | 131,260 | 14,604 | 226.000 | 6.897 ms | 2 | 1,056 B | 424 B |
| 2 | deep d3 / 1 | 131,388 | 14,668 | 217.000 | 6.622 ms | 3 | 1,056 B | 440 B |
| 3 | deep-narrow d4 / 1 | 130,764 | 14,540 | 217.000 | 6.622 ms | 4 | 1,032 B | 440 B |
| 4 | baseline d2 / 2 | 35,244 | 14,476 | 17.000 | 0.519 ms | 7 | 1,056 B | 440 B |

The 32,768 Hz timer is too coarse to make the node 0/node 4 rows a controlled batch comparison,
and different physical boards would add another confound. The controlled follow-up therefore
flashed the same node 0 and same baseline weights twice and used Zephyr's 64 MHz profiling timer.
Only the ten steady four-neighbor samples from each 20-second full-mesh window are compared:

| node-0 image | linked Flash B | static SRAM B | estimated scratch B | cycle mean | p50 | p95 | max | mean latency | p50 latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| message batch 1 | 35,456 | 14,156 | 436 | 35,786.6 | 35,358.5 | 37,716.9 | 39,633 | 559.17 us | 552.48 us |
| message batch 2 | 35,472 | 14,476 | 724 | 34,070.2 | 33,378.5 | 36,165.3 | 37,032 | 532.35 us | 521.54 us |

Batch 2 reduced mean cycles by 4.80% and median cycles by 5.60% in this same-board sample. It cost
16 B linked Flash, 320 B static SRAM, and 288 B estimated inference scratch; minimum inference
stack free changed from 1,032 B to 1,000 B, while the radio thread remained the overall minimum at
432 B. The raw traces are
`artifacts/hardware/20260731/node0-batch1-fine-mesh20.jsonl` and
`artifacts/hardware/20260731/node0-batch2-fine-mesh20.jsonl`.

This A/B is directional rather than final: ten samples per image, non-interleaved flashes, one
model and one topology, and cycles only. No DUT is wired through PPK2, so there is no measured
current, energy-per-inference, or proof that fewer RHS reads save energy.

The capacity estimator now models the official M4 kernel's two-row RHS reuse. For each message
chunk it counts `ceil(chunk_rows / 2)` RHS traversals; with six valid neighbors, batch sizes
`1,2,3,4,6` therefore require `6,3,4,3,3` RHS traversals respectively. Batch 3 is worse than 2
because each three-row chunk leaves an odd tail. Larger batches can reduce function-call count but
do not reduce RHS traversal below three, while accumulator scratch grows as
`4 * output_tile * message_batch`. Only batch 1/2 currently have the production-kernel integer
golden and board A/B; batch greater than 2 is an unvalidated search candidate, not an acceleration
claim.

## Interpreting The Capacity Results

“20-second scheduling candidate” was an imprecise phrase. The active firmware base period is
**20 milliseconds**. A candidate first has to finish raw inference within that period, then leave
measured margin for scheduling jitter, mailbox aggregation, radio work, and the role-selected duty
cycle. The tiled width-128 result passes only the raw-inference screen; a full end-to-end 20 ms
radio schedule is still an acceptance test.

Width 289 was the first **one-axis** capacity bound: it was the largest point where hidden,
sensor-embed and message-embed widths were forced equal. It was never a global model maximum.

An earlier real-board campaign varied hidden, sensor-embed, message-embed and message dimensions
independently. Eight actual direct-DSP Zephyr links around 1.019 M parameters first found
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

The final current-source/toolchain rebuild gives three build-only brackets. Scalar
`h=320,se=16,me=128,m=8,d=3` exports 1,019,575 parameters and uses 1,048,496 B Flash (80 B free),
while `m=9` overflows. Direct-SMLAD `m=7` exports 1,019,121 parameters and uses 1,048,128 B, while
`m=8` overflows. CMSIS tile 16 `m=2` exports 1,016,851 parameters and uses 1,048,244 B Flash
(332 B free), while `m=3` overflows. These clean-link results bind source snapshot
`be68f753...`, Zephyr/CMSIS revisions, compiler, generated header, flashable HEX and diagnostic
ELF. They have zero release margin and no current boot, latency, energy or quality evidence, so
they are physical-Flash boundary probes rather than the "maximum stable deployed model."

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
uv run python scripts/hardware/search_capacity.py \
  --config configs/experiments/indoor_fire_pm_deploy_resource.yaml --cmsis-nn \
  --cmsis-output-tile 16 --cmsis-message-batch 1 \
  --shape h=16,se=16,me=16,m=8,d=2 \
  --checkpoint runs/architecture/_exploratory/pm_deployable_contract_v2/baseline_d2/seed_13/qat/qat.pt \
  --release-margin-bytes 32768 \
  --work-dir runs/architecture/_exploratory/pm_deployable_contract_v2/trained_resource_builds/baseline_d2_seed13_causal_v2 \
  --output runs/architecture/_exploratory/pm_deployable_contract_v2/trained_resources/baseline_d2_seed13_causal_v2.json
# Repeat for validation-median QAT checkpoints wide-d2 seed 7, deep-d3 seed 7 and
# deep-narrow-d4 seed 13 before producing the combined report.
uv run python scripts/profile_deployable_models.py \
  --config configs/experiments/indoor_fire_pm_deploy_resource.yaml \
  --processed data/processed/official/indoor_fire_pm_fold_0 \
  --resource-report runs/architecture/_exploratory/pm_deployable_contract_v2/trained_resources/baseline_d2_seed13_causal_v2.json \
  --resource-report runs/architecture/_exploratory/pm_deployable_contract_v2/trained_resources/wide_d2_seed7_causal_v2.json \
  --resource-report runs/architecture/_exploratory/pm_deployable_contract_v2/trained_resources/deep_d3_seed7_causal_v2.json \
  --resource-report runs/architecture/_exploratory/pm_deployable_contract_v2/trained_resources/deep_narrow_d4_seed13_causal_v2.json \
  --seeds 7 13 23 --epochs 1 --qat-epochs 8 --max-steps 512 --device cuda \
  --out runs/architecture/_exploratory/pm_deployable_contract_v2 --resume
uv run python scripts/hardware/search_capacity.py \
  --shape h=320,se=16,me=128,m=8,d=3 \
  --shape h=320,se=16,me=128,m=9,d=3 --no-stop-on-failure
uv run python scripts/reevaluate_checkpoint.py PATH --device cuda --dry-run
uv run python scripts/summarize_cv_evaluations.py --root runs/fire_cv/_exploratory \
  --run-prefix indoor_fire_pm_cv --folds 0 1 2 --seed 7 \
  --out /tmp/fire_pm_cv_causal_v2.json --dry-run
uv run python scripts/compare_quantization.py --float-epochs 70 --qat-epochs 100 \
  --qat-learning-rate 3e-4

uv run --frozen python scripts/hardware/summarize_profile.py \
  artifacts/hardware/20260731/node0-batch1-fine-mesh20.jsonl
uv run --frozen python scripts/hardware/summarize_profile.py \
  artifacts/hardware/20260731/node0-batch2-fine-mesh20.jsonl
uv run --frozen pytest -q tests/test_capacity_search.py tests/test_cmsis_message_batch.py \
  tests/test_profile_summary.py
```
