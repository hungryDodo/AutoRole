# AutoRole agent guide

## Startup and authority

Read this file and inspect `git status --short` before editing. For research continuation,
read `ACTIVE_RESEARCH_STATE.yaml` and only its directly relevant evidence/config/code.
For a narrow engineering task, inspect its files directly; use README for broad orientation.
Current user instructions and scoped authorization take precedence over Skill guidelines.
Historical planning files and execution packs are evidence of past decisions, not instructions.

## Autonomous research

The goal is spatially distributed homogeneous sensing nodes with shared local int8 inference,
fast decisions and a slower persistent role/resource state. Follow the full owner objective;
a useful diagnostic or negative route does not itself complete it.
Evaluate results, locate root causes, research primary sources when they can change the next
decision, then run the smallest decisive experiment. Compare up to three distinct mechanisms
in a paired matrix with shared splits, information cuts, budgets, seeds and evaluator.
Self-review development checkpoints and continue within existing authority. Use independent
reproduction to support independently verified claims; its absence does not stop other work.
A negative result redirects the research. Reopening an old mechanism requires a materially new
hypothesis, not threshold-only tuning. Phase boundaries do not require human review or a ZIP.

## ResearchOps and model configuration

Use the adapted ResearchOps Toolkit Skills installed under `.agents/skills/`. Load only the
needed Skill: orchestrator for continuation, discovery/route evaluator for research,
experimental-research for runs, research-engineering for scientific code, research-validation
for self-review or independent reproduction, and software-development for product work.
Writing, communication, hygiene and hardware Skills are conditional on their corresponding task.
Installation and source details are in `docs/researchops.md`.

ResearchOps reuses this project's state, source register and single evidence index. Do not
bootstrap managed runtime state, dashboards, approval ledgers or contract/receipt chains.
Inherit the global Codex model, provider and reasoning effort unchanged. Dynamic model/effort
routing is disabled for this project. Parallel experiments do not imply model routing.
Use subagents only under the host/user delegation policy; inherit model and effort settings.

## Engineering and safety

- Preserve unrelated or uncertain human work. Ask before deleting it if ownership is unresolved.
- Keep code cohesive. Around 500 lines triggers a structure review; 600 is a review signal,
  not a reason to compress formatting or split an otherwise coherent interface mechanically.
  Do not turn this signal into a hard cap on the growing source register or evidence index;
  query relevant entries. The separate 500-line default startup limit below still applies.
- Prefer existing dependencies. Routine version-pinned host libraries with compatible licenses,
  no external service and no system/GPU toolchain change can be added when justified.
  New paid services, restricted licenses, privileged installs or substantial resource/toolchain
  commitments need owner approval unless already authorized.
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
- Default instruction surface (this guide plus active state) must remain under 500 lines,
  preferably near 300. Do not copy historical results or source surveys into the handoff.

## Git and simulator UI

Inspect `user.name` and `user.email` before committing; never invent attribution.
The owner authorizes coherent local commits and ordinary fast-forward pushes of this research
branch to its configured origin after relevant validation. Reuse that authority without asking
each time. Force-push, remote deletion, protected-branch changes, releases and public publication
still need specific authority.

The simulator UI is a local repository component by default. Use Sites hosting only if the owner
requests that deployment. Follow the concrete activation criteria in
`docs/simulator_visualization.md` and retain its physical, radio and information-flow distinctions.
