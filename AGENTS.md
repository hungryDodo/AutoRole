# AGENTS.md

This is the only agent entry point for AutoRole.

## Mandatory startup

Read these files in order before implementation:

1. `AGENTS.md`
2. `SPEC.md`
3. `PLAN.md`
4. `docs/planning/current_task.md`
5. `docs/planning/progress.md`
6. `docs/planning/findings.md`

Read `EXPERIMENT_INDEX.jsonl` only when auditing or adding evidence. The six startup files are
deliberately short; do not rebuild append-only planning logs or parallel approval ledgers.

## Current boundary

The repository is paused for human review. Do not start training, scientific experiments, fresh
evaluation, Q7 continuation, board activity or PPK2 work without a new owner instruction. Dry
plans, read-only audits and deterministic software tests remain allowed.

## Working rules

- Keep the shared nRF52840/int8 direction and reuse the common simulator, physical-world, causal
  episode, transport, data, export and hardware primitives.
- Do not restore retired ESP32 code, one-shot runners, copied contracts, terminal registries or
  superseded planning history. Git history and the latest internal-review ZIP are the recovery
  boundary.
- Hand-written files should stay near 500 lines; 600 lines requires a responsibility split.
- Use deterministic one-thread tests first. Test layers are documented in `tests/SUITES.md`.
- A retained experiment belongs in the single `EXPERIMENT_INDEX.jsonl`, with config, commit,
  command, summary, raw path, byte size and SHA-256. Positive and negative evidence are equal.
- Before any existing non-dry runner, use `scripts/check_terminal_namespace.py`; a closed ID is a
  terminal boundary, not permission to copy or rename a recipe.
- Hardware and PPK2 require explicit owner approval at the time of the physical action.
- WESAD is research/non-commercial only and requires its official attribution/citation.
- Use `apply_patch` for tracked edits. Preserve unrelated human changes and inspect `git status`
  at every milestone.
- Before committing, inspect the configured human Git identity. Never invent an agent identity or
  add an AI co-author trailer.

## Optional local skills

`superpowers` and `planning-with-files` may be used only if their local `SKILL.md` files exist.
They are absent in the current checkout; the fact is recorded in `docs/planning/findings.md` and
must not block ordinary work.
