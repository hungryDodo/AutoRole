# Integer Inference Contract

## Active Contract: `legacy_q7_v1`

The first deployable contract is intentionally simple and bit-testable. Every tensor in the
hand-written firmware graph uses signed Q0.7 storage:

- Scale: `1 / 128` for sensor values, masks, hidden state, messages, weights, and bias.
- Range: integer `[-128, 127]`, representing `[-1.0, 0.9921875]`.
- Linear accumulator: signed 32-bit integer.
- Bias contribution: `bias_q7 * 128` before multiply-accumulate terms.
- Requantization: divide by 128 with round-half-away-from-zero.
- Activation: optional ReLU followed by int8 saturation.
- State update: saturating `hidden + delta`; it is not the floating model's `tanh`.
- Message output: saturating linear output; it is not the floating model's `tanh`.
- Legacy role representation: role-head Q7 logits, argmax discrete role, then Q7 one-hot
  (`127` for the selected role) as message-head conditioning.

The exporter writes contract and provenance macros into `weights_autorole.h`. Export without
a checkpoint is deterministic from the config seed and is marked
`AUTOROLE_EXPORT_HAS_TRAINED_CHECKPOINT=0`; it is a build/smoke artifact, not a trained model.
Missing checkpoints and incompatible state dictionaries fail rather than silently exporting
different weights.

## Acceptance Oracle

`autorole.export.integer_reference.IntegerAutoRoleReference` parses the generated header and
executes the graph using integer-only Python operations. `tests/test_int8_golden.py` compiles
the production C++ kernel with the same header and compares hidden state, role, outgoing
message, and every task logit across a seeded multi-step mailbox sequence.

Run:

```bash
uv run pytest -q tests/test_export.py tests/test_int8_golden.py
```

## Calibration Boundary

`activation_scales_autorole.h` contains observed floating activation ranges. Under
`legacy_q7_v1` they are explicitly diagnostic-only; firmware does not pretend to consume
them. A future contract may use per-layer weight scales, int32 bias, calibrated multipliers
and shifts. Such a version must receive its own contract identifier and Python/C++ golden
tests before it replaces Q7 v1.

Float training metrics and integer-reference metrics are distinct. The known tanh/softmax
differences mean floating checkpoints cannot support deployment-quality claims until evaluated
through the integer reference (or a later validated quantization-aware path).
