# cleanup_audit.md

Last updated: 2026-04-26
Phase: 1.5 Repository Hygiene and Mainline Consolidation

## Audit Method

- Performed repository-wide grep-based reference scans (rg unavailable in container).
- Checked references in Python, shell/scripts, CMake, markdown, tests, Dockerfile, docker-compose.
- Excluded large asset trees and build artifacts where appropriate.

## Consolidation Decision Matrix

| Path/Item | Current Use | Mainline Need | Referenced By Active Mainline | Decision | Risk | Rollback |
|---|---|---|---|---|---|---|
| argos_sim/ | Legacy ARGoS simulation code | No | No runtime dependency; references only in historical docs/comments | delete | Loss of in-tree ARGoS files for direct browsing | Restore from git history (`git checkout <commit> -- argos_sim`) |
| python_sim/ | Legacy Python simulation prototypes | Partial (deferred) | Referenced in planning/history, not active imports | defer (legacy keep) | Scope drift if treated as active | Keep untouched; migrate selectively later |
| integration_tests/ | Legacy sim-to-real scripts | Partial (deferred) | Referenced in plan as optional/report path | defer (legacy keep) | Outdated assumptions in scripts | Keep compile-only checks for now |
| esp32_firmware/ | Legacy firmware prototype | Deferred | No active SwarmSense imports | defer (legacy keep) | Duplicate firmware mental model | Keep as reference; no expansion |
| swarm_firmware/ | Candidate hardware baseline | Future phase | Referenced in plan for later phases | defer (legacy keep) | Build artifacts and mixed states | Keep; avoid changes in cleanup phase |
| edge_gateway/ | Legacy orchestration skeleton | Deferred support role | No active swarm_sense imports | defer (legacy keep) | Reintroduction of centralized decision logic | Restrict role to logging/orchestration/metrics |
| datasets/ | Historical external datasets mount/assets | No (for new pipeline internals) | Docker volumes and docs only | defer (legacy keep) | Confusion with swarm_sense dataset pipeline | Clarify in root README |
| llms/ | Historical external model assets | No | Docker volumes and docs only | defer (legacy keep) | Scope contamination toward LLM tasks | Clarify in root README |
| PROJECT_BRIEFING.md (root) | Historical handover doc | No | Referenced by legacy docs | archive-docs | Broken links in old notes | Moved to docs/archive/briefings |
| findings.md/progress.md/task_plan.md (root) | Duplicate planning state | No | Historical references only | archive-docs | Split-brain planning risk if left at root | Moved to docs/archive/exploration |
| findings/ (root dir) | Historical exploration notes | No | Historical references only | archive-docs | Discovery noise in active tree | Moved to docs/archive/exploration/findings_bundle |
| docs/planning/* | Active planning authority | Yes | Yes | keep-active | None | N/A |
| AGENTS.md / SPEC.md / PLAN.md | Active governance/spec/plan | Yes | Yes | keep-active | None | N/A |
| Dockerfile / docker-compose.yml | Dev environment entrypoints | Yes | Yes | keep-active | None | N/A |

## Specific Phase 1.5 Actions Executed

1. Removed argos_sim/ from active tree.
2. Migrated root historical markdown into docs/archive/.
3. Added root README.md reflecting swarm_sense mainline.
4. Added docs/README.md and docs/archive/README.md navigation/policy files.
5. Added docs/archive/exploration/argos_legacy.md historical pointer.

## Dependency Findings Summary

- No active runtime dependency from swarm_sense/ or tests/test_dataset_pipeline.py to argos_sim/.
- Most references to removed/migrated paths were historical documentation references.
- docker-compose keeps external mounts for datasets/ and llms/; retained as environment-level legacy assets.

## Replacement Mapping For Removed Root Planning Files

- old root findings.md -> docs/archive/exploration/findings_phase0_legacy.md (historical)
- old root progress.md -> docs/archive/exploration/progress_phase0_legacy.md (historical)
- old root task_plan.md -> docs/archive/exploration/task_plan_legacy.md (historical)
- active planning state -> docs/planning/findings.md, docs/planning/progress.md, docs/planning/current_task.md

## Phase 2.06 Additions (2026-04-26)

1. `legacy/` directory created as canonical home for deprecated code.
2. `python_sim/` and `integration_tests/` migrated to `legacy/`.
3. Old results in `python_sim/results/` and `integration_tests/paper_data/` deleted.
4. `edge_gateway/`, `esp32_firmware/`, `swarm_firmware/` deferred (Phase 4+).
5. `datasets/` and `llms/` confirmed as docker volume mounts (external assets, not moved).
6. `.gitignore` created to prevent future artifact pollution.

## Residual Legacy Cleanup Backlog (Deferred)

1. edge_gateway/ — deferred to Phase 2.1+ if logging/orchestration needed.
2. esp32_firmware/ — deferred to Phase 4 (hardware profiling).
3. swarm_firmware/ — deferred to Phase 4 (hardware baseline).
4. datasets/ and llms/ — docker volume mounts, external assets, never move.
