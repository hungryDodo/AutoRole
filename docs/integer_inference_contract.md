# Integer Inference Contract

## Active continuous contract: `continuous_q7_v2`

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
header. `quantize_raw_sensor_q7` is the Python reference for adapter/driver tests. The current
replay/relay and power-profile paths already supply Q0.7 inputs; a future physical sensor driver
must implement this front end or provide an independently golden-tested integer-equivalent
calibration. Historical configs without the field are explicitly labelled
`prequantized_q0.7_legacy_unspecified_frontend`; they are not silently promoted.

The exporter writes contract and provenance macros into `weights_autorole.h`. Export without
a checkpoint is deterministic from the config seed and is marked
`AUTOROLE_EXPORT_HAS_TRAINED_CHECKPOINT=0`; it is a build/smoke artifact, not a trained model.
Missing checkpoints and incompatible state dictionaries fail rather than silently exporting
different weights.

## Acceptance Oracle

`autorole.export.integer_reference.IntegerAutoRoleReference` parses either declared contract and
executes the graph using integer-only Python operations. `tests/test_int8_golden.py` compiles the
production C++ kernel with the same header and compares hidden state, role latent, five decoded
gates, outgoing message, and every task logit across a seeded multi-step mailbox sequence. Separate
goldens cover legacy v1 and continuous v2, including state-update depth three.

QAT export independently exercises three non-empty mailbox slots with distinct payloads, ages and
slot encodings, and compares the decoded unsigned-Q8 action in addition to every int8 output. The
export is rejected on any one-LSB mismatch.

Run:

```bash
uv run pytest -q tests/test_export.py tests/test_int8_golden.py
```

## Calibration Boundary

`activation_scales_autorole.h` contains observed floating activation ranges. Under
both Q7 contracts they are explicitly diagnostic-only; firmware does not pretend to consume
them. A future contract may use per-layer weight scales, int32 bias, calibrated multipliers
and shifts. Such a version must receive its own contract identifier and Python/C++ golden
tests before it replaces Q7 v1.

Float training metrics and integer-reference metrics are distinct. The known tanh/softmax
differences mean floating checkpoints cannot support deployment-quality claims until evaluated
through the integer reference (or a later validated quantization-aware path).

The corrected matched-budget real-task screen makes that boundary concrete. Training only one
epoch per upstream stage produced the earlier unstable baseline/wide/deep results and a poor
three-fold QAT aggregate. Extending the same bad parent to 24 QAT epochs did not repair it. With
teacher/student/AutoRole/QAT budgets matched at 4/4/4/8, however, three PM time folds by three seeds
produce floating AutoRole/QAT causal validation AUPRC
`0.937205 +/- 0.044129` / `0.955060 +/- 0.045083`. Test is excluded from model selection.

Standard train-only z-score remains the baseline even though about 5.25% of fold-1 train values
clip at the Q0.7 boundary: the learned QAT model preserves validation quality. A p99.9
robust-symmetric denominator reduced clipping below 0.06% but reduced matched validation AUPRC to
about 0.667, so it is a rejected ablation rather than an automatic improvement. Per-layer affine
scaling, learned clipping/step size and range regularization remain replaceable future contracts;
each requires a new identifier and Python/C++ golden parity before deployment.
