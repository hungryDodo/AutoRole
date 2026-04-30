# Documentation Map

**Authority**: This file is the single source of truth for which documents are authoritative, what they cover, and where new documents should go. It is the definitive reference for any question about "which document should I read / update?"

---

## Document Authority Rules

| Question | Answer |
|-----------|--------|
| Which doc is the current plan? | `docs/planning/current_task.md` + `PLAN.md` |
| Which doc has long-term spec? | `SPEC.md` |
| Which doc has phase history? | `docs/planning/progress.md` |
| Which doc has technical judgments? | `docs/planning/findings.md` |
| Which doc is active right now? | `docs/planning/current_task.md` |
| Can I use docs/archive/? | Only for historical context, never as current instruction |
| Where do I put a new doc? | `docs/planning/` (if active planning) or `docs/archive/` (if historical) |

---

## Root Entrypoints (always authoritative for their domain)

| File | Responsibility | NOT responsible for |
|------|---------------|---------------------|
| `README.md` | Human landing page: what this project is, current phase, quick-start commands | Planning details, technical specs |
| `AGENTS.md` | Agent operational rules: how to work in this repo, skill workflow | Project overview, phase plans |
| `SPEC.md` | Long-term research specification: research goals, non-goals, core questions | Short-term progress, implementation details |
| `PLAN.md` | Long-term phase plan: phases, risks, acceptance criteria | Current task state, session logs |

---

## Active Planning Files (under `docs/planning/`)

These files are the **active working state** of the project. They are updated after every task/phase.

| File | Purpose | When to update | Written by |
|------|---------|----------------|------------|
| `current_task.md` | Current phase focus, completed items, next step | After phase/task transitions | Any agent |
| `progress.md` | Phase completion log, test results, git-status summary | After every session/task | Any agent |
| `findings.md` | Durable technical judgments, design decisions, environment quirks | After any significant discovery | Any agent |
| `doc_inventory.md` | All-docs audit and relationship map | After Phase 2.05; update when docs change | Phase 2.05 |
| `phase2_1_plan.md` | Phase 2.1 execution plan (do not execute yet) | Created Phase 2.05 | Phase 2.05 |
| `phase2_4_plan.md` | Phase 2.4 execution plan | Created Phase 2.35 | Phase 2.35 |
| `phase2_4_results.md` | Phase 2.4 sweep results and analysis | Created Phase 2.4 | Phase 2.4 |
| `phase2_4_task_plan.md` | Phase 2.4 task tracking | Created Phase 2.4 | Phase 2.4 |
| `repo_audit.md` | Phase 0 module reuse vs legacy mapping | Phase 0 complete | Phase 0 |
| `cleanup_audit.md` | Phase 1.5 deletion/migration decisions | Phase 1.5 complete | Phase 1.5 |
| `literature_notes.md` | Research literature references | When encountered | Any agent |

**Update rule**: If you modified code, updated a CLI, or discovered something important, at least one of these files must reflect it before the session ends.

---

## Active Module Docs (under `swarm_sense/`, `swarm_sense/*/`)

Module docs explain how to use a specific component. They do NOT carry global planning authority.

| File | Responsibility | NOT responsible for |
|------|---------------|---------------------|
| `swarm_sense/README.md` | Mainline overview, directory structure, testing commands | Phase plans, governance rules |
| `swarm_sense/datasets/README.md` | Dataset pipeline: preprocess, download, fixture usage | Model training, protocol design |
| `swarm_sense/experiments/README.md` | Experiment CLIs: model_family, rate-distortion | Dataset acquisition, hardware |
| `swarm_sense/models/README.md` | (future) Model registry and implementations | — |
| `swarm_sense/protocols/README.md` | (future) Protocol and role-policy | — |
| `swarm_sense/firmware/README.md` | (future) ESP32-S3 firmware | — |

---

## Archive (`docs/archive/`)

Historical reference only. **Never use as current instruction.**

| Path | What it covers |
|------|---------------|
| `docs/archive/README.md` | Archive policy and scope |
| `docs/archive/briefings/` | Historical handover docs |
| `docs/archive/exploration/` | Phase 0 exploratory findings (edge_gateway, firmware, simulation, llms_datasets, argos_legacy) |
| `docs/archive/exploration/findings_bundle/` | Individual Phase 0 exploration reports |

**Rule**: If a doc in docs/archive/ conflicts with an active planning doc, the active planning doc wins.

---

## What Goes Where

| Document type | Where to put it |
|---------------|-----------------|
| Current phase/task state | `docs/planning/current_task.md` |
| Session results and test output | `docs/planning/progress.md` |
| Design decision or technical judgment | `docs/planning/findings.md` |
| Multi-session execution plan | `docs/planning/<phase>_plan.md` |
| Module usage guide | `swarm_sense/<module>/README.md` |
| Historical reference | `docs/archive/<topic>.md` |
| Root human overview | `README.md` |
| Agent rules and skill workflow | `AGENTS.md` |

---

## What NOT to Do

- **Do not** create planning documents at the repo root. All active planning is under `docs/planning/`.
- **Do not** use `docs/archive/` content as current instruction — it is explicitly historical-only.
- **Do not** create duplicate planning files (e.g., root-level `findings.md` alongside `docs/planning/findings.md`).
- **Do not** leave subagent or skill output only in conversation context — always consolidate to `docs/planning/`.
- **Do not** use legacy module docs (under `python_sim/`, `swarm_firmware/`, `edge_gateway/`, etc.) as active guidance — these are deferred reference.

---

## Updating This File

This map must be updated whenever:
- A new module doc is created
- A new phase plan is created
- A document is moved to or from archive
- A document's authority status changes

Last updated: 2026-04-26 (Phase 2.05)
