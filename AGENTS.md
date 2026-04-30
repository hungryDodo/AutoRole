# AGENTS.md

This file defines how any coding agent should work in this repository.

## Mandatory Startup Rule

For every new chat session, and every time switching to another agent mode, read this file first.

Required reading order before doing any implementation:
1. AGENTS.md
2. SPEC.md
3. PLAN.md
4. docs/planning/current_task.md
5. docs/planning/progress.md
6. docs/planning/findings.md

Do not start coding before the reading sequence is complete.

## Skill Workflow Requirements

### When to Use Skills

This project uses two official skills. Agents **MUST** invoke these skills before taking any significant action:

#### 1. superpowers (always-check)

- **When**: Before ANY creative work, complex implementation, multi-step task, or refactoring.
- **What it does**: Establishes skill invocation discipline — check if a skill applies before acting.
- **Rule**: "If there is even a 1% chance a skill might apply, invoke it." Rationalizing that it doesn't apply is prohibited.
- **Skill path**: `.claude/plugins/cache/superpowers-marketplace/superpowers/5.0.7/skills/using-superpowers/SKILL.md`

#### 2. planning-with-files (mandatory for multi-step tasks)

- **When**: For any task involving 5+ tool calls, cross-session state, or phase-level work.
- **What it does**: Uses persistent markdown files as working memory instead of volatile context.
- **Planning files go in**: `docs/planning/` (NOT root level)
- **Files to maintain**:
  - `docs/planning/current_task.md` — current task/phase status
  - `docs/planning/progress.md` — session log, test results, completed items
  - `docs/planning/findings.md` — durable technical judgments, design decisions, pitfalls
- **Skill path**: `.claude/plugins/cache/planning-with-files/planning-with-files/2.35.0/skills/planning-with-files/SKILL.md`
- **CRITICAL**: Every skill/subagent output must be consolidated into docs/planning/ files. Do not leave分裂的多个状态源.

#### Skill Availability Fallback

If a skill is unavailable or fails to load:
1. Record the failure in `docs/planning/findings.md` under a new "Skill Failures" section.
2. Continue with ordinary workflow (no skill required to proceed).
3. Do not block on unavailable skills.

### Skill Usage in This Project

| Situation | Required Skill |
|-----------|---------------|
| Multi-step task, phase work | planning-with-files |
| Complex implementation, refactoring | superpowers |
| Bug investigation | superpowers (systematic-debugging) |
| Code review | superpowers (requesting-code-review) |
| Simple single-step fix | No skill needed |

### Post-Skill Output Rule

After using any skill or subagent:
- All findings, decisions, and artifacts must be written to `docs/planning/`
- Never leave planning state only in the conversation context
- A task is not complete until docs/planning/ files are updated

## Scope And Intent

This repository has legacy exploratory assets. The active research direction is defined in SPEC.md and PLAN.md.

Do:
- Reuse validated assets where they fit the current SPEC.
- Prefer incremental, reviewable changes.
- Keep legacy code available unless explicit deletion is approved.

Do not:
- Do blind large refactors.
- Make unrelated large changes.
- Introduce unapproved heavy dependencies.

## Coding Conventions

- Keep changes minimal and phase-aligned.
- Preserve existing public interfaces unless required by plan.
- Use clear module boundaries:
  - dataset pipeline
  - experiment config and runners
  - protocol/representation
  - firmware/runtime profiling
- Prefer pure functions and explicit config objects for experiments.
- Add concise comments only where logic is non-obvious.
- Record assumptions in docs/planning/findings.md.

## Testing Conventions

- Every phase must define smoke tests and acceptance tests.
- Prefer fast deterministic tests first, then longer profiling runs.
- Do not skip existing tests when touching related modules.
- When adding scripts, include at least one dry-run or lintable sanity check.
- Document test commands in PLAN.md and progress logs.

## Subagent Strategy

Use subagents for parallel read-only analysis and design decomposition:
- Repo audit subagent: module reuse and legacy mapping.
- Literature subagent: related-work categorization notes.
- Dataset pipeline subagent: dataset API and preprocessing contract.
- Experiment design subagent: profiling schema and metrics matrix.
- Firmware planning subagent: ESP32-S3 runtime/profiling requirements.

Rules:
- Subagents can analyze in parallel.
- Final authoritative decisions must be merged into SPEC.md, PLAN.md, and docs/planning/*.
- Avoid fragmented plans across separate ad-hoc files.

## Planning File Discipline

All phase conclusions must be written back to docs/planning.

At task completion:
- Update docs/planning/progress.md.

When discovering important technical judgments:
- Update docs/planning/findings.md.

When phase focus changes:
- Update docs/planning/current_task.md.

If any planning-with-files or superpowers workflow generates plan/findings/progress files:
- Consolidate them under docs/planning/ as the single source of truth.

## Archive Document Policy

- Files under docs/archive/ are historical reference only.
- Archive files must not override AGENTS.md, SPEC.md, PLAN.md, or docs/planning/*.
- If archive content conflicts with active planning files, active planning files are authoritative.

## Change Safety

- No mass deletion in planning phases.
- No architectural rewrites outside current phase scope.
- If a structural move is needed, document migration path and rollback plan first.
