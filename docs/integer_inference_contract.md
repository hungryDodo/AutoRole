# Integer Inference Contract

## Continuous contracts: `continuous_q7_v2` and task-scaled v3

The continuous-role deployment contract is intentionally simple and bit-testable. The actor-kernel
boundary and every tensor inside the hand-written firmware graph use signed Q0.7 storage:

- Scale: `1 / 128` for normalized sensor inputs, masks, hidden state, messages, weights, and bias.
- Range: integer `[-128, 127]`, representing `[-1.0, 0.9921875]`.
- Linear accumulator: signed 32-bit integer.
- Bias contribution: `bias_q7 * 128` before multiply-accumulate terms.
- Requantization: divide by 128 with round-half-away-from-zero.
- Activation: optional ReLU followed by int8 saturation.
- State update: saturating `hidden + delta`; it is not the floating model's `tanh`.
- Message output: saturating linear output; it is not the floating model's `tanh`.
- Continuous role representation: all five role-head Q7 logits remain a dynamic latent, map
  independently to sensing/communication/compute/message/task gates as exact unsigned values
  `latent_q7 + 128`, and directly condition the message head. Argmax is retained only as
  legacy-compatible telemetry, not as the message input.

`continuous_q7_task_scale_v3` changes only the external task-output storage semantics. Hidden
state, messages, role latent, weights, biases, accumulators and requantization remain exactly the
Q0.7 rules above. A raw task byte represents
`raw * 2^AUTOROLE_TASK_OUTPUT_SCALE_LOG2 / 128`; the first retained candidate uses log2 `1`, so
one LSB is `1/64` and the semantic range is `[-2.0, 1.984375]`. The task head is divided by two
when initialized from its float parent, preserving its pre-quantization semantic output. Export,
deployment hashes, the static compute graph, Python reference and firmware all fail closed when
the v3 identifier and scale disagree. This widens task range without claiming per-layer affine
quantization or changing physical model capacity.

`legacy_q7_v1` remains a selectable baseline. It uses the same arithmetic but replaces the
message-head role input with argmax Q7 one-hot. The same argmax selects one row from the exported
five-by-five unsigned-Q8 legacy action table; Python uses a straight-through hard selection during
training, so the forward scheduler action is discrete while gradients still flow through the
softmax surrogate. Exported headers declare exactly one contract and a separate role-message
macro; firmware, Python reference, and C++ golden fail closed if they disagree.

Mailbox metadata is also integer-defined. For slot index `i` among `M` slots, the fourth Q7 value
is `floor(127 * (i + 1) / M) / 128`; link quality is currently the firmware constant `127/128`.
Dataset edge weights may be used only through the explicit host-only routing option and are not a
deployable QAT input until firmware supplies the same measured value.

Raw sensor units do not magically have Q0.7 scale. New QAT checkpoints bind a separate
`autorole.sensor-input-quantization` contract with exact channel order, train-only fitted mean and
denominator, normalization provenance, int8 dtype, seven fractional bits, half-away rounding and
saturation. For channel `c`, the required front end is:

```text
normalized[c] = (raw[c] - mean[c]) / denominator[c]
q7[c] = saturate_int8(round_half_away(normalized[c] * 128))
```

The exporter writes those arrays and `AUTOROLE_SENSOR_FRONTEND_AFFINE_Q7=1` into the weights
header. `quantize_raw_sensor_q7` is the Torch-free NumPy reference for adapter/driver tests; its
shared primitives live in `autorole.utils.q7` and remain re-exported by `models.quant`.
`sensor_source_quantize_affine_q7` provides the matching generic C++ scalar conversion, including
the reference's floating-point operation order near half ties. Host goldens exercise calibration,
saturation and invalid inputs, not MCU timing or physical sensor identity.

The current replay/relay and power-profile paths already supply Q0.7 inputs. The optional TEMP
driver instead emits legacy quarter-Celsius counts: these are not calibrated Q7 model inputs.
An affine weights header combined with raw TEMP is now rejected at compilation until an explicit
channel/unit mapping is implemented; indexed mean/denominator arrays do not identify temperature.
A physical driver must bind those units and implement the frontend or an independently
golden-tested integer equivalent. No board, Flash/stack, latency or energy claim follows from the
host-only double-precision helper. Historical configs without the field are explicitly labelled
`prequantized_q0.7_legacy_unspecified_frontend`; they are not silently promoted.

The exporter writes contract and provenance macros into `weights_autorole.h`. Export without
a checkpoint is deterministic from the config seed and is marked
`AUTOROLE_EXPORT_HAS_TRAINED_CHECKPOINT=0`; it is a build/smoke artifact, not a trained model.
Missing checkpoints and incompatible state dictionaries fail rather than silently exporting
different weights.

## Acceptance Oracle

`autorole.export.integer_reference.IntegerAutoRoleReference` parses all three declared contracts and
executes the graph using integer-only Python operations. `tests/test_int8_golden.py` compiles the
production C++ kernel with the same header and compares hidden state, role latent, five decoded
gates, outgoing message, and every task logit across a seeded multi-step mailbox sequence. Separate
goldens cover legacy v1, continuous v2 and task-scaled v3, including state-update depth three.

QAT export independently exercises three non-empty mailbox slots with distinct payloads, ages and
slot encodings, and compares the decoded unsigned-Q8 action in addition to every int8 output. The
export is rejected on any one-LSB mismatch.

Run:

```bash
uv run pytest -q tests/test_export.py tests/test_int8_golden.py
```

## Calibration Boundary

`activation_scales_autorole.h` contains observed floating activation ranges. Under
all current Q7 contracts they are explicitly diagnostic-only; firmware does not pretend to consume
them. A future contract may use per-layer weight scales, int32 bias, calibrated multipliers
and shifts. Such a version must receive its own contract identifier and Python/C++ golden
tests before it replaces Q7 v1.

Float training metrics and integer-reference metrics are distinct. The known tanh/softmax
differences mean floating checkpoints cannot support deployment-quality claims until evaluated
through the integer reference (or a later validated quantization-aware path).

The corrected real-task screen makes that boundary concrete. The deployment-entry config enables
QAT for export, but the former stage resolver did not disable it for student or AutoRole; therefore
the old `0.937205/0.955060` comparison was not float-to-QAT and is invalid. The resolver now forces
all non-QAT stages to `enabled=false, mode=float`, removes stale sensor-input quantization, and
enables Q7 only in the final stage.

QAT checkpoint choice is also part of the contract. Saving the final 24th epoch gives baseline/wide
validation AUPRC `0.972851 +/- 0.016102` / `0.880830 +/- 0.153417`; evaluating validation only after
each epoch and restoring the earliest best state gives `0.986483 +/- 0.012140` /
`0.997088 +/- 0.002168`. The chosen epoch/metric/direction/value is recorded in both checkpoint and
manifest, and test is evaluated only after selection. Across the same nine runs the float parents
are `0.998391 +/- 0.001876` / `0.999739 +/- 0.000342` for baseline/wide.

Standard train-only z-score remains the baseline even though some folds clip at Q0.7. A p99.9
robust-symmetric denominator reduces fold-0 clipping below 0.06%, but corrected float AutoRole
already falls to `0.884486 +/- 0.004863` versus standard `0.996725 +/- 0.002176`; it is rejected
without spending a longer QAT budget. Per-layer affine scaling, learned clipping/step size and range
regularization remain replaceable future contracts; each needs a new identifier and Python/C++
golden parity before deployment.
