# Findings Compatibility Log

Durable findings belong in [`../../STATUS.md`](../../STATUS.md). This short file records only
startup-workflow compatibility events.

## Skill Failures

- 2026-08-30: The requested `superpowers` skill was unavailable at
  `.claude/plugins/cache/superpowers-marketplace/superpowers/5.0.7/skills/using-superpowers/SKILL.md`.
  Continued with the ordinary repository workflow.
- 2026-08-30: The requested `planning-with-files` skill was unavailable at
  `.claude/plugins/cache/planning-with-files/planning-with-files/2.35.0/skills/planning-with-files/SKILL.md`.
  Continued with the ordinary repository workflow.

## Startup Compatibility

- 2026-08-30: `SPEC.md`, `PLAN.md` and the three legacy planning entry points were absent after
  repository convergence. Restored only small pointers/logs; retired planning history remains in
  Git and the documented pre-convergence snapshot.

## Physical Semantics

- 2026-08-30: Legacy named graphs remain unit-hop/abstract and retain their v1 output bytes. New
  physical claims must use `PhysicalRadioGraph`, which mechanically binds the exact metre
  positions, Euclidean link distances, graph hash and event-network scenario.
- 2026-08-30: The v2 radio graph is a fixed-radius, pair-keyed rule so adding nodes never removes an
  existing common-node candidate link. The backend still uses synthetic uniform loss/timing; this
  is coherent geometry, not calibrated RF evidence.
- 2026-08-30: The engineering seam alone is not a scientific result. No causal-task headroom,
  learner, Q7 or hardware claim is authorized until the owner resumes the project and a new task
  is admitted under the `shared_world_v1` boundary.
