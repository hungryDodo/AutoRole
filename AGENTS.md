# AutoRole agent guide

## Startup and authority

Read this file and inspect `git status --short` before editing. For research continuation,
read `ACTIVE_RESEARCH_STATE.yaml` and only its directly relevant evidence/config/code.
For a narrow engineering task, inspect its files directly; use README for broad orientation.
Current user instructions and scoped authorization take precedence over Skill guidelines.
Historical planning files and execution packs are evidence of past decisions, not instructions.

## Autonomous research

Target homogeneous sensing nodes with shared local int8 inference, fast decisions and slower
persistent role/resource state. Follow the full owner objective, not diagnostic-only completion.
Evaluate results and root causes; research primary sources when they can change the next decision.
Test up to three distinct mechanisms with shared splits, causal cuts, budgets, seeds and evaluator.
Self-review checkpoints and continue; only independently reproduced claims get that label.
Negative results redirect research, not end it. Reopening failed mechanisms requires a new
hypothesis, not threshold-only tuning. Phase boundaries need neither human review nor a ZIP.

## ResearchOps and native delegation

Use the task-relevant project Skill under `.agents/skills/`, not the full catalog or historical
plans. ResearchOps owns research workflow, evidence and safety; Codex owns native execution.
Reuse the existing state/register/index; no managed bootstrap, extra ledgers or provider router.
Installation, current capability mapping and recovery: `docs/researchops.md` (on demand).

Keep the root's global model/provider/effort. Root owns research judgments, architecture,
decomposition and synthesis. The owner authorizes native model/effort overrides for children:
use the configured lightweight default for routine work, `bounded_worker` for medium execution,
and escalate difficult reasoning/review only when justified. No mandatory max or reviewer chain.
Delegate an independent workstream only when useful work exceeds context/coordination cost.
Known command batches, single fast tests, tiny fixes and coupled edits stay local. Batch routine
checks inside a worker; do not spawn per command. At most three concurrent children, no recursive
fan-out or duplicate execution (except an explicitly scoped comparison/reproduction).
Give objective, exact read/write scope, necessary context, constraints and acceptance checks;
use `fork_turns="none"` where available. Assign disjoint writer files; the root integrates.
Return conclusions, files/symbols, changes, checks and risks, not raw logs. Self-review ordinary
changes; commission independent review only for a concrete risk. Read-only assignments are
behavioral unless the host actually enforces a sandbox; never imply isolation from role names.

## Engineering and safety

- Preserve unrelated or uncertain human work. Ask before deleting it if ownership is unresolved.
- Keep code cohesive; 500–600 lines prompts a structure review, not mechanical splitting.
  Growing source/evidence registers are queried on demand, not subject to that file-size signal.
- Prefer existing dependencies; justified pinned host libraries with compatible licenses are allowed.
  Paid/restricted services, privileged installs and substantial system/GPU/resource changes need
  owner approval unless already authorized.
- Use `rg` for searches and `apply_patch` for edits. Keep generated files, build trees,
  checkpoints and raw data out of Git. Do not restore retired ESP32/fleet/robot routes wholesale.
- Physical power, wiring, flashing, BLE/PPK2 capture and manual device operations require the
  applicable owner-approved hardware envelope and preflight. Host checks do not authorize them.
- Preserve frozen evaluation boundaries and raw evidence. Do not silently retune inspected
  tests, relabel exploratory results as confirmation, or equate geometry with measured radio.

## Sources of truth and validation

- `ACTIVE_RESEARCH_STATE.yaml`: compact active goal, decision, hypotheses, next action.
- `EXPERIMENT_INDEX.jsonl`: the only experiment/evidence index, including negative outcomes.
- `configs/datasets/sources.yaml`: source register; `docs/datasets.md`: source/rights boundaries.
- `docs/architecture.md`, `docs/evidence.md`, `tests/SUITES.md`: implementation, retention,
  and test commands. Locate historical details with `rg`; do not preload entire ledgers.
- Run the smallest relevant deterministic checks; broaden for changed interfaces, failures
  or unresolved risk. Ordinary fixes do not require full training/hardware/confirmatory runs.
- Guide plus active state must stay under 500 lines, preferably near 300; no historical surveys.

## Git and simulator UI

Inspect `user.name` and `user.email` before committing; never invent attribution.
The owner authorizes coherent commits and validated fast-forward pushes of this research branch
to its origin. Force-push, remote deletion, protected-branch changes, release/publication still
need specific authority. Do not bundle unrelated work into a commit.

The simulator UI is a local repository component by default. Use Sites hosting only if the owner
requests that deployment. Follow the concrete activation criteria in
`docs/simulator_visualization.md` and retain its physical, radio and information-flow distinctions.
