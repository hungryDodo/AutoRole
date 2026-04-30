# Clean vs Dirty Migration Audit

## Source Repo: /home/appuser/projects/swarm_research
## Clean Repo: /home/appuser/SwarmSense_clean

## Top-level Directory Comparison

| Directory | Source? | Clean? | Status |
|-----------|---------|--------|--------|
| datasets | yes | NO (excluded) | Correct - external data mount |
| llms | yes | NO (excluded) | Correct - external model assets |
| .claude | yes | NO (excluded) | Correct - agent state/cache |
| esp32_firmware | yes | NO (excluded) | Correct - legacy Arduino prototype |
| swarm_firmware | yes | NO (excluded) | Correct - legacy host_sim/QEMU |
| legacy | yes | NO (excluded) | Correct - archived old code (argos_sim, python_sim, integration_tests) |
| firmware | yes | YES (esp32s3_swarmsense) | Active Phase 3.4+ ESP-IDF target |
| swarm_sense | yes | YES | Active mainline |
| tests | yes | YES | Active |
| docs | yes | YES | Active |
| edge_gateway | yes | YES | Questionable - see below |
| docker-compose.yml | yes (root) | YES (renamed docker-compose.example.yml) | Correctly transformed |

## Key Questions Answered

**1. Is anything missing from clean that shouldn't be?**

No. The clean repo has the full active stack:
- `firmware/esp32s3_swarmsense/` — active Phase 3.4+ ESP-IDF firmware (CMakeLists.txt, components/, main/, sdkconfig)
- `swarm_sense/` — active mainline Python package (models, protocols, experiments, datasets, export)
- `tests/` — 47 test files covering all major subsystems
- `docs/` — active planning docs (docs/planning/) and archive (docs/archive/)
- `edge_gateway/` — present but deferred/questionable (see Q7)

All deleted directories from source (legacy/, swarm_firmware/, esp32_firmware/, argos_sim/, python_sim/, integration_tests/, datasets/, llms/, .claude/) are correctly excluded as they are either legacy, external data/assets, or build/agent cache.

**2. Is anything in clean that shouldn't be?**

Yes — several empty placeholder directories exist in `swarm_sense/`:

| Path | Issue |
|------|-------|
| `swarm_sense/models/cnn1d/` | Empty dir — real code is `swarm_sense/models/cnn1d.py` |
| `swarm_sense/models/dscnn/` | Empty dir — real code is `swarm_sense/models/dscnn.py` |
| `swarm_sense/models/mlp/` | Empty dir — real code is `swarm_sense/models/mlp.py` |
| `swarm_sense/models/tcn/` | Empty dir — no TCN implementation exists |
| `swarm_sense/models/tinyhar_like/` | Empty dir — no TinyHAR-like implementation exists |
| `swarm_sense/experiments/hardware_projection/` | Empty dir — no content |
| `swarm_sense/experiments/role_emergence/` | Empty dir — no content |
| `swarm_sense/protocols/messages/` | Empty dir — message types defined in `protocols/gossip/message.py` |
| `swarm_sense/protocols/quantization/` | Empty dir — no quantization code |
| `swarm_sense/protocols/role_policy/` | Empty dir — no role_policy code |
| `swarm_sense/tools/export_tflite/` | Empty dir — no TFLite export tool |
| `swarm_sense/tools/profiling/` | Empty dir — no profiling tool |
| `swarm_sense/tools/report/` | Empty dir — no reporting tool |
| `swarm_sense/firmware/` | Empty dir — ESP32 firmware lives at `/firmware/esp32s3_swarmsense/` (different path!) |
| `swarm_sense/export/model/weights/` | Empty dir — no weights checked in |
| `edge_gateway/configs/gateway.yaml` | Single config file with no active usage |
| `edge_gateway/src/` | 5 Python files; coordinator.py, gn_aggregator.py reference "swarm_sense" but no active imports |

**3. Are there orphaned empty directories that add noise?**

Yes. All directories in the table above (Q2) are empty placeholder directories that serve no functional purpose. They were likely created as anticipated future locations that were never populated. They should be removed.

**4. Are there build artifacts or __pycache__ remaining?**

No. The `github_pre_push_audit.md` confirms zero `.pyc` files, zero build artifacts (`.bin`, `.elf`, `.o`, `.a`), and `.gitignore` properly covers `__pycache__/`, `.pytest_cache/`, and `firmware/**/build/`.

**5. Are there large files (>5MB) present?**

No. Verified by `github_pre_push_audit.md`: `find . -type f -size +5M -not -path "./.git/*"` returns 0 files.

**6. Is the .gitignore complete and correct?**

Yes. `.gitignore` covers:
- `/datasets/`, `/llms/` (external data)
- `/.claude/` (agent state)
- `firmware/**/build/` (ESP-IDF build artifacts)
- `__pycache__/`, `*.py[cod]`, `.pytest_cache/`
- Various output directories (outputs/, artifacts/, runs/)

**7. Should edge_gateway/ be in clean?**

QUESTIONABLE. Evidence:
- `edge_gateway/src/coordinator.py` imports `from swarm_sense import KNowerMessage` — but `swarm_sense` is not installed in the edge_gateway context
- `edge_gateway/src/gn_aggregator.py` references `GN Aggregator` and `swarm_sense`
- No active tests reference edge_gateway
- `github_pre_push_audit.md` notes edge_gateway as "deferred support role" — not current
- The `cleanup_audit.md` deferred edge_gateway to "Phase 2.1+ if logging/orchestration needed"

Verdict: edge_gateway/ should be REMOVED from the clean repo. It contains legacy orchestration code with no active references and creates confusion about the project's focus (distributed TinyML sensing, not centralized gateway management).

**8. Is docker-compose properly sanitized?**

Yes. `docker-compose.yml` at source was renamed to `docker-compose.example.yml` in clean with all local paths replaced by placeholders (`/your/local/project/path/...`) and safe env var syntax (`${HTTP_PROXY:-}`, `${HTTPS_PROXY:-}`). No real secrets remain.

## Is anything missing from clean that shouldn't be?

No. The active stack is complete.

## Is anything in clean that shouldn't be?

Yes — multiple items:
1. **Empty placeholder directories** in `swarm_sense/` (models subdirs, protocols subdirs, tools subdirs, experiments subdirs)
2. **edge_gateway/** directory — legacy, no active references, should be removed
3. **swarm_sense/firmware/** empty directory — confusing, actual firmware is at `/firmware/esp32s3_swarmsense/`

## Summary of Required Actions

| Action | Location | Reason |
|--------|----------|--------|
| DELETE | `swarm_sense/models/{cnn1d,dscnn,mlp,tcn,tinyhar_like}/` | Empty placeholder dirs |
| DELETE | `swarm_sense/experiments/{hardware_projection,role_emergence}/` | Empty placeholder dirs |
| DELETE | `swarm_sense/protocols/{messages,quantization,role_policy}/` | Empty placeholder dirs |
| DELETE | `swarm_sense/tools/{export_tflite,profiling,report}/` | Empty placeholder dirs |
| DELETE | `swarm_sense/firmware/` | Empty dir, real firmware is at /firmware/ |
| DELETE | `swarm_sense/export/model/weights/` | Empty dir |
| DELETE | `edge_gateway/` | Legacy, no active imports, deferred indefinitely |