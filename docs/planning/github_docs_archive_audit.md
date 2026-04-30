# docs/archive Audit

## Files in docs/archive/

| File | Size | Lines |
|------|------|-------|
| README.md | 554 B | 15 |
| briefings/PROJECT_BRIEFING.md | 20 KB | 524 |
| exploration/argos_legacy.md | 589 B | 15 |
| exploration/findings_bundle/edge_gateway.md | 2.7 KB | 80 |
| exploration/findings_bundle/firmware.md | 5.4 KB | 133 |
| exploration/findings_bundle/integration_deployment.md | 4.7 KB | 115 |
| exploration/findings_bundle/llms_datasets.md | 3.6 KB | 76 |
| exploration/findings_bundle/simulation.md | 6.5 KB | 177 |
| exploration/findings_phase0_legacy.md | 785 B | 24 |
| exploration/progress_phase0_legacy.md | 855 B | 23 |
| exploration/task_plan_legacy.md | 1.1 KB | 34 |
| **Total** | **88 KB** | **1,216** |

## Content Analysis

### README.md
Archive policy file. Establishes that active docs (AGENTS.md, SPEC.md, PLAN.md, docs/planning/*) take authority over archive content. 15 lines, mostly metadata.

### briefings/PROJECT_BRIEFING.md (524 lines, 20 KB)
Large handover document from Phase 0 project origin (~2026-04-26). Contains:
- Project overview, architecture diagrams, component inventory
- Status table showing ARGoS, ESP32 firmware, edge gateway, integration tests, LLM integration
- Technical specs, deployment config, git history
- Risk tables and交接建议
- References: ARGoS (deleted), edge_gateway (incomplete/TODO), integration_tests (deleted), swarm_research paths (old workspace name)

**Problems**: References deleted directories (argos_sim, integration_tests), old path `/home/appuser/projects/swarm_research/`, mentions edge_gateway TODO items that are no longer current, HMAC signature defect mentioned at `hmac_auth.c:24` which may still exist but is not actionable from docs.

### exploration/argos_legacy.md (15 lines)
Single-page note stating ARGoS was removed from active tree in Phase 1.5 because mainline shifted to swarm_sense/ HAR/IMU pipeline. Points to git history for recovery. No active references.

### exploration/findings_bundle/edge_gateway.md (80 lines)
Agent-3 output from Phase 0 parallel exploration. Documents edge_gateway architecture (GNNAggregator, GatewayManager, Coordinator, Monitor). Explicitly marked with TODO:
- `gn_aggregator.py:41` - GNN aggregation logic not implemented
- `gateway_manager.py:24` - Master/backup election not implemented
- No ESP32 communication implemented

**Problems**: Entire document describes unimplemented components. The actual edge_gateway implementation may have changed significantly since this was written.

### exploration/findings_bundle/firmware.md (133 lines)
Agent-2 output from Phase 0. Documents esp32_firmware/ and swarm_firmware/ structure, double-core design, message protocol, Voter/HMAC/RateLimiter/Reputation components. Notes several code defects:
- HMAC signature bug at `hmac_auth.c:24`
- swarm_core HMAC is placeholder at `swarm_core.c:138`
- WiFi Mesh is simulation not real ESP-MESH
- HAL functions are placeholder stubs
- node_id circular dependency issue

**Problems**: Document captures Phase 0 firmware exploration; some findings (like HMAC defect) are security-relevant but the actual code state may differ. No way to verify which issues still apply.

### exploration/findings_bundle/integration_deployment.md (115 lines)
Agent-5 output from Phase 0. Documents Docker deployment, sim_to_real_validator.py, paper_data_generator.py. References integration_tests/ (deleted from git, confirmed in git status). Validates against theoretical WiFi path loss model, notes n=5 Voter convergence failure (31.6% > 25% tolerance).

**Problems**: References deleted integration_tests/ directory. Hardcoded proxy `dodo_shellcrack:7890` and path `/data/home/guorun/` reflect specific dev environment, not portable.

### exploration/findings_bundle/llms_datasets.md (76 lines)
Agent-4 output from Phase 0. Model and dataset inventory (14+ LLMs, 7 datasets). Notes license risks (Llama 3.1 community license, ShareGPT CC-BY-NC-4.0), data quality issues (AI ethics filter content, git conflict markers), hardcoded HuggingFace path `/data/shared/llms/`.

**Problems**: Primarily an inventory reference. LLM model availability and dataset status may have changed. The hardcoded paths are non-portable.

### exploration/findings_bundle/simulation.md (177 lines)
Agent-1 output from Phase 0. ARGoS and Python simulation exploration:
- ARGoS: CBBA controller, Voter Model SFC controller, experiment configs, run_experiments.py, analyze_results.py
- Python: VoterModel, ResponseThresholdModel, CBBA, benchmark.py
- Notes: TODO in voter_model_sfc.cpp social force calculation, CBBA BuildBundle() incomplete logic, ARGoS wireless_medium typo

**Problems**: References ARGoS (deleted). Python sim missing README. Multiple TODO comments reflect incomplete code state from Phase 0.

### exploration/findings_phase0_legacy.md (24 lines)
Old root findings.md migrated from project root. Agent task allocation table (Agent-1 through Agent-5) mapping to argos_sim, esp32_firmware, edge_gateway, llms/datasets, integration_tests. References deleted directories.

### exploration/progress_phase0_legacy.md (23 lines)
Old root progress.md migrated from project root. Phase 1/2/3 completion log showing Agent exploration tasks completed and output file list (PROJECT_BRIEFING.md + 5 findings files).

### exploration/task_plan_legacy.md (34 lines)
Old root task_plan.md migrated from project root. Phase timeline showing Phase 1 (completed), Phase 2 (completed), Phase 3 (completed). Target output was PROJECT_BRIEFING.md and 5 findings files.

## Referenced from Active Docs?

Yes, but as historical context only:

| Active Doc | Reference Type |
|------------|----------------|
| README.md:80 | Mentions archive for ARGoS historical context |
| AGENTS.md:135 | States archive files are historical reference only |
| docs/planning/cleanup_audit.md | Documents migration INTO archive as done work |
| docs/planning/doc_inventory.md | Explicitly classifies all archive files as "archive" status, not active |
| docs/planning/clean_vs_dirty_migration_audit.md | Mentions docs/archive in scope |

**No active references** that would break if archive were removed. All active docs treat archive as historical only.

## Classification

| File | Keep/Remove | Reason |
|------|-------------|--------|
| README.md | **Remove** | Policy file with no active authority; AGENTS.md already covers hierarchy. |
| briefings/PROJECT_BRIEFING.md | **Remove** | 524-line Phase 0 handover doc referencing deleted dirs (argos_sim, integration_tests) and invalid paths. Superseded by current SPEC.md/PLAN.md. |
| exploration/argos_legacy.md | **Remove** | 15-line pointer to git history; git history already accessible. |
| exploration/findings_bundle/edge_gateway.md | **Remove** | Documents TODO-state code from Phase 0; edge_gateway may have evolved significantly. |
| exploration/findings_bundle/firmware.md | **Remove** | Phase 0 exploration output; many code defects may no longer apply. Superseded by active code review. |
| exploration/findings_bundle/integration_deployment.md | **Remove** | References deleted integration_tests/ directory. Hardcoded env-specific paths. |
| exploration/findings_bundle/llms_datasets.md | **Remove** | Phase 0 inventory; model/dataset availability likely stale. Hardcoded non-portable paths. |
| exploration/findings_bundle/simulation.md | **Remove** | References deleted ARGoS; documents TODO-state code from Phase 0. |
| exploration/findings_phase0_legacy.md | **Remove** | Task allocation table referencing deleted dirs. No current reference value. |
| exploration/progress_phase0_legacy.md | **Remove** | Phase completion log for completed Phase 0 work. |
| exploration/task_plan_legacy.md | **Remove** | Phase timeline for completed Phase 0 work. |

## Recommendation

**Completely remove docs/archive/**

Rationale:
1. All files are Phase 0/Phase 1 legacy materials from the project's early exploration stage
2. No active docs depend on archive content -- all references treat it as historical only
3. Active planning docs (AGENTS.md, SPEC.md, PLAN.md, docs/planning/*) are already authoritative per the archive's own policy
4. Several files reference deleted directories (argos_sim/, integration_tests/) or invalid paths (/home/appuser/projects/swarm_research/) making them misleading
5. Files documenting TODO-state code (edge_gateway.md) are stale -- the actual edge_gateway implementation may have evolved
6. Git history already preserves the full provenance of all archive contents
7. The 88 KB archive adds minimal historical value while creating maintenance confusion (perennial "is this still relevant?" question)
8. This audit itself demonstrates the archive content has been evaluated and found superseded by current active docs

The cleanup_audit.md already documented the migration INTO archive as completed work. Completing the removal is the logical final step.