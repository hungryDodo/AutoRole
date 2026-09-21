---
name: astra-orchestrator
description: Delegate substantial independent AutoRole execution through Codex native agents with bounded context and cost-aware model selection. Use for parallel workstreams or explicit delegation; keep trivial or tightly coupled tasks local.
---
# Astra Orchestrator

Dispatch only; ResearchOps retains research/evidence/safety. Do not change the Goal,
permissions, hooks, provider or root configuration through this Skill.

## Dispatch

- Astra root owns task interpretation, architecture, research judgment, conflict resolution
  and synthesis. Project medium is the default; high/max is for hard control tasks, not routine use.
- Read current mappings from `.codex/config.toml`: `readonly_scout` for read-only exploration,
  evidence/tests/logs/research; the lightweight default for routine bounded work;
  `bounded_worker` for involved coding/debugging; `critical_reviewer` only for consequential,
  difficult or high-risk review. Never make strong review a mandatory stage.
- Reuse verified mappings within the session. Refresh the catalog only after a configuration
  change or availability failure; do not scan upstream, global settings or hooks per dispatch.
- Spawn only when independent execution saves meaningful root work. Batch related checks;
  keep tiny tasks local. Respect configured concurrency/depth; assign one writer per scope.
- Track each dispatch to a result or explicit failure. Retry or reassign once only when the
  expected information justifies it; root resolves conflicting findings before synthesis.
- Give objective, scope/ownership, necessary context, constraints and acceptance checks.
  Use `fork_turns="none"`, not the main conversation or historical ledger.
- Prefer the host's native role selection. With the collaboration wrapper, which has no role
  selector, pass the mapped model/effort and bounded role instructions explicitly. That call
  does not select a role TOML. Explorer/tester/researcher are task scopes, not extra personas.
  Child system/project context is still inherited even without conversation history.
- On model unavailability, inspect the host catalog (only model/effort fields), then retry once
  with an adequate tier. On capacity exhaustion, reuse an eligible idle worker or work locally;
  disclose fallback without repeated spawning or interrupting unrelated work. Do not start
  another CLI session to evade the host limit. No router.

Workers return conclusion, files/symbols, changes, commands/results and risks—not raw logs.
Root checks decisive evidence without rerunning an entire validated worker task by default.
Before completion, root inspects the final diff, material findings and highest-value checks;
do not infer completion from a worker summary alone.
Role instructions bound ownership; no recursive spawn, commit or push unless assigned.
Read-only scope is procedural unless sandbox-enforced; a role grants no wider permissions.

Installation provenance and current capability verification: `docs/researchops.md` (on demand).
