# Continuous Role Boundary

AutoRole keeps the five named discrete roles as a measurable legacy baseline. They are not
the final role representation.

The continuous path treats the five role-head outputs as a dynamic latent vector and decodes
it into five independent gates in `[0, 1]` (Python) or `[0, 255]` (firmware): sensing,
communication, compute, message, and task. The first decoder is deliberately parameter-free:
it clamps a linear mapping from latent `[-1, 1]` to gate `[0, 1]`. This produces a small,
reversible, bit-testable boundary without claiming that the mapping is mathematically final.

`ContinuousRoleDecoder` and `LegacyDiscreteRoleDecoder` share `RoleActionTensor`; callers use
`AutoRoleCell.decode_role()` and do not depend on decoder internals. The message head uses the
clamped continuous latent when `roles.mode: continuous`, while the baseline continues to use
softmax role probabilities.

Firmware stores both representations:

- `AutoRoleState.role_latent`: the Q7 role-head vector.
- `AutoRoleState.action`: the decoded five-dimensional `RoleLatentAction`.
- `AutoRoleState.role`: legacy argmax for baseline comparison and human-readable logs.

The scheduler derives sampling period, inference period, receive window, transmit gate and
payload size from the continuous action. Structured `AR1 STEP` telemetry prints latent, action,
legacy role and task summary. The Python/C++ golden test covers the latent and action fields.

Smoke command:

```bash
uv run python scripts/run_sim.py --config configs/continuous_role_smoke.yaml --steps 8 --monitor none
```

Future learned decoders, adapters, elastic subnetworks, or conditionally executed heads can
replace this decoder behind the same boundary and must be compared against the legacy and
linear-continuous baselines.
