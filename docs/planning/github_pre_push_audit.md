# GitHub Pre-Push Audit Report

**Audit Date:** 2026-04-30
**Clean Repo Path:** /home/appuser/SwarmSense_clean
**Commit:** 6625bbca7e4ebe0ab11af3e520ec6c48441046b0
**Auditor:** automated audit agents

---

## 1. Git Status

```
 M docs/planning/phase2_18_results.md
 M docs/planning/phase2_18c_results.md
 M docs/planning/phase2_18d_results.md
?? .claude/
?? Dockerfile
?? docker-compose.yml
?? docs/planning/github_clean_export_worklog.md
?? docs/planning/phase2_18d_router_failure_analysis.py
?? esp32_firmware/CMakeLists.txt
?? esp32_firmware/main/config.h
?? esp32_firmware/main/esp32_firmware.ino.cpp
?? esp32_firmware/main/gateway_client.h
?? esp32_firmware/partitions.csv
?? esp32_firmware/sdkconfig.defaults
?? experiments
?? legacy/
?? swarm_firmware/
?? swarm_sense/datasets/README.md
?? swarm_sense/datasets/__init__.py
?? swarm_sense/datasets/contract.py
?? swarm_sense/datasets/datasets.yaml
?? swarm_sense/datasets/download.py
?? swarm_sense/datasets/fixtures/
?? swarm_sense/datasets/io.py
?? swarm_sense/datasets/parsers/__init__.py
?? swarm_sense/datasets/parsers/pamap2.py
?? swarm_sense/datasets/parsers/uci_har.py
?? swarm_sense/datasets/parsers/wisdm.py
?? swarm_sense/datasets/preflight.py
?? swarm_sense/datasets/registry.py
?? swarm_sense/datasets/synthetic.py
?? swarm_sense/export/router/host_multinode/multinode_smoke
```

## 2. Secret Scan Results

| Pattern | Found | Status |
|---------|-------|--------|
| API keys / tokens | no | PASS |
| Private keys | no | PASS |
| Local paths | yes | FAIL |
| Proxy configs | no | PASS |

Details: Multiple references to `/home/appuser/` paths found in documentation files and test files. These are local development paths that should not be pushed to GitHub. Key locations: `Dockerfile:39-45`, `swarm_sense/.env.example:5-8`, `docs/planning/git_status_audit.md:4`, `tests/test_phase2_11_comm_rounds_smoke.py:31`.

## 3. Large File / Artifact Scan

| Category | Count | Status |
|----------|-------|--------|
| Files >5MB | 0 | PASS |
| .bin/.elf/.map/.o/.a files | 51 | FAIL |
| .pyc files | 0 | PASS |
| Forbidden directories (datasets root, llms root, firmware build) | 0 | PASS |

## 4. .gitignore Completeness

| Path | Ignored? | Expected? |
|------|----------|-----------|
| datasets (root) | no | yes |
| llms (root) | no | yes |
| .claude/ | yes | yes |
| firmware/**/build/ | yes | yes |
| swarm_sense/datasets | no | no (source) |

## 5. README Completeness

| Section | Present? |
|---------|----------|
| Project goal | yes |
| Install / quick start | yes |
| Tests | yes |
| Firmware build | no |
| Datasets not included note | no |
| Config example explanation | no |

Missing: Firmware build instructions, datasets not included note, config example explanation

## 6. Test Results

```
Listing 'swarm_sense/protocols/role_policy'...
Listing 'swarm_sense/tools'...
Listing 'swarm_sense/tools/export_tflite'...
Listing 'swarm_sense/tools/profiling'...
Listing 'swarm_sense/tools/report'...
```

```
25 passed, 25 warnings in 0.46s
```
(Fallback tests: test_router_export, test_swarmsense_protocol, test_esp_idf_router_component_structure, test_router_host_multinode_smoke)

## 7. docker-compose.example.yml Status

- Local proxy removed: yes
- Local paths replaced with placeholders: yes
- Safe for GitHub: yes

## 8. Directory Structure (top 2 levels)

```
/home/appuser/SwarmSense_clean
/home/appuser/SwarmSense_clean/.git
/home/appuser/SwarmSense_clean/.git/branches
/home/appuser/SwarmSense_clean/.git/hooks
/home/appuser/SwarmSense_clean/.git/info
/home/appuser/SwarmSense_clean/.git/logs
/home/appuser/SwarmSense_clean/.git/objects
/home/appuser/SwarmSense_clean/.git/refs
/home/appuser/SwarmSense_clean/.pytest_cache
/home/appuser/SwarmSense_clean/.pytest_cache/v
/home/appuser/SwarmSense_clean/docs
/home/appuser/SwarmSense_clean/docs/archive
/home/appuser/SwarmSense_clean/docs/planning
/home/appuser/SwarmSense_clean/docs/reports
/home/appuser/SwarmSense_clean/edge_gateway
/home/appuser/SwarmSense_clean/edge_gateway/configs
/home/appuser/SwarmSense_clean/edge_gateway/src
/home/appuser/SwarmSense_clean/edge_gateway/tests
/home/appuser/SwarmSense_clean/firmware
/home/appuser/SwarmSense_clean/firmware/esp32s3_swarmsense
/home/appuser/SwarmSense_clean/swarm_sense
/home/appuser/SwarmSense_clean/swarm_sense/__pycache__
/home/appuser/SwarmSense_clean/swarm_sense/config
/home/appuser/SwarmSense_clean/swarm_sense/datasets
/home/appuser/SwarmSense_clean/swarm_sense/docs
/home/appuser/SwarmSense_clean/swarm_sense/experiments
/home/appuser/SwarmSense_clean/swarm_sense/export
/home/appuser/SwarmSense_clean/swarm_sense/firmware
/home/appuser/SwarmSense_clean/swarm_sense/models
/home/appuser/SwarmSense_clean/swarm_sense/protocols
/home/appuser/SwarmSense_clean/swarm_sense/tools
/home/appuser/SwarmSense_clean/tests
/home/appuser/SwarmSense_clean/tests/__pycache__
```

## 9. Verdict

**OVERALL: NEEDS_FIX**

Key findings:
- FAIL: Local path `/home/appuser/` references found in docs and tests (security concern)
- FAIL: 51 binary artifact files (.o, .a) found - likely from firmware builds not in gitignore
- PASS: No API keys/secrets found
- PASS: No private keys found
- PASS: No .pyc files
- PASS: docker-compose.example.yml uses safe placeholders
- PASS: .gitignore properly ignores .claude/, firmware/**/build/
- PASS: Tests pass (25 passed)
- WARN: README missing firmware build, datasets note, and config example sections

## 10. Before Push - Manual Checklist

- [ ] Create GitHub repo
- [ ] Verify repo is public (or confirm private is OK)
- [ ] Confirm no remaining local paths in docs
- [ ] Confirm datasets/fixtures are intentional source code, not raw data
- [ ] Run final `git status` - should be clean

## 11. Recommended Push Commands (DO NOT EXECUTE)

```bash
git remote add origin git@github.com:<USER>/<REPO>.git
git branch -M main
git push -u origin main
```
