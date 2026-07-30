# AGENTS.md

This file defines how coding agents should work in this repository.

## Mandatory Startup Rule

For every new chat session, and every time switching to another agent mode, read this file first.

Required reading order before implementation:

1. `AGENTS.md`
2. `SPEC.md`
3. `PLAN.md`
4. `docs/planning/current_task.md`
5. `docs/planning/progress.md`
6. `docs/planning/findings.md`

If any required file is missing, recreate the smallest useful version, record the gap in
`docs/planning/findings.md`, and continue.

## Skill Workflow Requirements

This project expects two local skills when available:

- `superpowers`: `.claude/plugins/cache/superpowers-marketplace/superpowers/5.0.7/skills/using-superpowers/SKILL.md`
- `planning-with-files`: `.claude/plugins/cache/planning-with-files/planning-with-files/2.35.0/skills/planning-with-files/SKILL.md`

Use `superpowers` before complex implementation, refactoring, or bug investigation.
Use `planning-with-files` for multi-step tasks, phase work, or tasks likely to need five or
more tool calls.

If a skill is unavailable or fails to load:

1. Record the failure in `docs/planning/findings.md` under `Skill Failures`.
2. Continue with ordinary workflow.
3. Do not block on unavailable skills.

## Scope And Intent

The active project is AutoRole-Tiny for homogeneous MCU sensor swarms:

- Main hardware path: nRF52840 with Zephyr/C++.
- Main runtime claim: shared local int8 model, decentralized inference, local messages,
  role-gated behavior.
- Main host code: PyTorch simulator, training scripts, architecture search, int8 export,
  tests, and paper scaffolding.

Do:

- Keep changes minimal and phase-aligned.
- Reuse validated assets that fit the active nRF52840 direction.
- Record assumptions and verification results under `docs/planning/`.

Do not:

- Restore obsolete ESP32 implementation files into the active tree.
- Make blind large refactors.
- Introduce unapproved heavy dependencies.

## Git Attribution

- Never invent or install an agent/bot identity such as `Codex`, `Claude`, or `AutoRole` for
  commits.
- Before committing, inspect the repository's existing `user.name` and `user.email`. If no
  verified human identity is configured, stop and ask instead of guessing.
- Preserve the original human author on cherry-picked or adapted commits. The human performing
  the integration may be recorded as committer.
- Do not add `Co-authored-by` trailers for an AI tool. Attribution and blame must resolve to the
  responsible human contributors.

## Code File Size

- Keep hand-written code files near or below 500 lines when practical.
- Treat 600 lines as a hard review threshold. Split files above it by responsibility before
  adding more behavior.
- Generated code, lockfiles, vendored sources, and append-only evidence logs are exempt from the
  numeric limit, but must still be justified and kept out of hand-written modules.
- Do not split cohesive code merely to reduce a line count; use the audit to expose mixed
  responsibilities and oversized interfaces.

## Testing Conventions

- Every phase must define smoke tests and acceptance tests.
- Prefer fast deterministic tests first, then longer profiling or hardware runs.
- Do not skip related existing tests when touching a module.
- When adding scripts, include at least one dry-run or sanity-check path.
- Document test commands and outcomes in `docs/planning/progress.md`.

## Planning File Discipline

All task conclusions must be written back to `docs/planning/`.

- Update `docs/planning/current_task.md` when the active focus changes.
- Update `docs/planning/progress.md` with completed work and test results.
- Update `docs/planning/findings.md` with durable decisions, defects, and pitfalls.
