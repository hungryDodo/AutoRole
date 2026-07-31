# Integer Inference Contract

## Active continuous contract: `continuous_q7_v2`

The continuous-role deployment contract is intentionally simple and bit-testable. Every tensor in
the hand-written firmware graph uses signed Q0.7 storage:

- Scale: `1 / 128` for sensor values, masks, hidden state, messages, weights, and bias.
- Range: integer `[-128, 127]`, representing `[-1.0, 0.9921875]`.
- Linear accumulator: signed 32-bit integer.
- Bias contribution: `bias_q7 * 128` before multiply-accumulate terms.
- Requantization: divide by 128 with round-half-away-from-zero.
- Activation: optional ReLU followed by int8 saturation.
- State update: saturating `hidden + delta`; it is not the floating model's `tanh`.
- Message output: saturating linear output; it is not the floating model's `tanh`.
- Continuous role representation: all five role-head Q7 logits remain a dynamic latent, map
  independently to sensing/communication/compute/message/task gates, and directly condition the
  message head. Argmax is retained only as legacy-compatible telemetry, not as the message input.

`legacy_q7_v1` remains a selectable baseline. It uses the same arithmetic but replaces the
message-head role input with argmax Q7 one-hot. Exported headers declare exactly one contract and a
separate role-message macro; firmware, Python reference, and C++ golden fail closed if they disagree.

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

The first matched real-task deployment screen makes that boundary concrete. On the two-channel PM
fold, the 3,799-parameter baseline's three-seed validation AUPRC changed from 0.999750 after the
floating AutoRole stage to 0.999623 after eight QAT epochs, a mean delta of -0.000127. Roughly
100k-parameter candidates lost 0.091--0.128 AUPRC under the same short budget. QAT therefore closes
the executable FP32/AMP-to-int8 path and can recover this baseline, but it does not guarantee
lossless conversion for every architecture. Per-layer affine scaling, range regularization and
longer convergence-controlled QAT remain replaceable future contracts, each requiring a new
identifier and Python/C++ golden parity before deployment.
