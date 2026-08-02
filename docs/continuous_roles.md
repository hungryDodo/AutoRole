# Continuous Role Boundary

AutoRole keeps the five named discrete roles as a measurable legacy baseline. They are not
the final role representation.

The continuous path treats the five role-head outputs as a dynamic latent vector and decodes
it into five independent gates in `[0, 1]` (Python) or `[0, 255]` (firmware): sensing,
communication, compute, message, and task. The first decoder is deliberately parameter-free:
for a Q7 latent integer `q`, it maps to the exact unsigned gate `q + 128`, represented in Python
as `(q + 128) / 255`. This produces a small, reversible, bit-testable boundary without claiming
that the mapping is mathematically final.

`ContinuousRoleDecoder` and `LegacyDiscreteRoleDecoder` share `RoleActionTensor`; callers use
`AutoRoleCell.decode_role()` and do not depend on decoder internals. The message head uses the
clamped continuous latent when `roles.mode: continuous`. The baseline uses a straight-through
argmax one-hot for the message head and selects the same exported discrete action-table row in
Python, the integer reference and firmware. A softmax is used only as its backward surrogate.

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

The first replaceable conditional-execution mode is now implemented behind this boundary. A
deterministic unsigned-Q8 credit scheduler can skip message/task kernels in Python, the integer
reference and firmware; skipped message outputs are not routed, head counters are observable, and
coverage-adjusted task metrics charge abstention. The current exploratory candidate executes about
18.95% of message heads and 92.62% of task heads on validation, but lowers calibrated F1, so it is
not the default. Future learned decoders, adapters and elastic subnetworks must be compared against
legacy, dense linear-continuous and this scheduled conditional baseline.
