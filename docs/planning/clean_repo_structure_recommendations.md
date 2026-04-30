# Clean Repo Structure Recommendations

## Tier 1: MUST FIX before GitHub upload

### 1. Remove all empty placeholder directories

These directories were created as anticipated future locations but never populated. They add noise and confusion.

```bash
# models/ placeholder subdirs (real code is in swarm_sense/models/*.py)
rmdir /home/appuser/SwarmSense_clean/swarm_sense/models/cnn1d/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/models/dscnn/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/models/mlp/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/models/tcn/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/models/tinyhar_like/

# experiments/ placeholder subdirs
rmdir /home/appuser/SwarmSense_clean/swarm_sense/experiments/hardware_projection/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/experiments/role_emergence/

# protocols/ placeholder subdirs (real code is in protocols/gossip/)
rmdir /home/appuser/SwarmSense_clean/swarm_sense/protocols/messages/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/protocols/quantization/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/protocols/role_policy/

# tools/ placeholder subdirs
rmdir /home/appuser/SwarmSense_clean/swarm_sense/tools/export_tflite/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/tools/profiling/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/tools/report/
```

### 2. Remove swarm_sense/firmware/ (misleading empty directory)

The actual ESP32-S3 firmware lives at `/firmware/esp32s3_swarmsense/`, NOT inside swarm_sense/. The swarm_sense/firmware/ directory is an empty placeholder that creates path confusion.

```bash
rmdir /home/appuser/SwarmSense_clean/swarm_sense/firmware/
```

### 3. Remove swarm_sense/export/model/weights/ (empty, weights not checked in)

```bash
rmdir /home/appuser/SwarmSense_clean/swarm_sense/export/model/weights/
```

### 4. Remove edge_gateway/ (legacy deferred code)

edge_gateway/ contains legacy orchestration code with no active imports from the main codebase. It should be removed entirely.

```bash
rm -rf /home/appuser/SwarmSense_clean/edge_gateway/
```

---

## Tier 2: SHOULD FIX before GitHub upload

### 1. Add swarm_sense/models/ architecture note

The models/ directory contains flat `.py` files (cnn1d.py, dscnn.py, mlp.py, registry.py) rather than subdirectories. This is correct for this project but may confuse readers. Consider adding `swarm_sense/models/README.md` explaining:
- Models are implemented as single `.py` files (not subdirs)
- Registry at `models/registry.py`
- No weight files checked in — use export pipeline

### 2. Add swarm_sense/protocols/ architecture note

`swarm_sense/protocols/gossip/` contains all active protocol code. The sibling subdirs (messages/, quantization/, role_policy/) are empty and will be removed in Tier 1. The active structure should be documented.

### 3. Verify firmware/esp32s3_swarmsense/components/ has active router component

From `github_pre_push_audit.md`, the ESP-IDF router component structure exists and tests pass. Confirm `firmware/esp32s3_swarmsense/components/router/` has all required files (router.c, router.h, CMakeLists.txt) and compiles cleanly with `idf.py build`.

### 4. Consider adding a root-level CONTRIBUTING.md or .github/ directory

For GitHub upload, consider adding:
- `.github/ISSUE_TEMPLATE.md` — bug report, feature request templates
- `CONTRIBUTING.md` — development setup instructions

---

## Tier 3: DEFER to future development

### 1. Legacy directories (already excluded from clean)

These are correctly absent from the clean repo. Do not re-add:
- `legacy/` (archived argos_sim, python_sim, integration_tests)
- `swarm_firmware/` (host_sim/QEMU firmware baseline)
- `esp32_firmware/` (legacy Arduino prototype)
- `datasets/` (external data mount)
- `llms/` (external model assets)
- `.claude/` (agent state)

### 2. Firmware expansion (Phase 4+)

The `firmware/esp32s3_swarmsense/` structure is complete for Phase 3.4+ current needs. Future phases may add additional components (sensor drivers, power management) — defer until needed.

### 3. Dataset download automation

Currently datasets require manual download. Future work may add automated download scripts with checksum verification — defer.

---

## Recommended Final Structure

After Tier 1 cleanup, the clean repo should look like:

```
/home/appuser/SwarmSense_clean/
├── AGENTS.md
├── PLAN.md
├── README.md
├── SPEC.md
├── Dockerfile
├── docker-compose.example.yml
├── .gitignore
│
├── docs/
│   ├── DOCS_MAP.md
│   ├── README.md
│   ├── planning/          # Active planning (60+ phase worklogs/results)
│   └── archive/          # Historical docs (briefings, exploration)
│
├── firmware/
│   └── esp32s3_swarmsense/
│       ├── CMakeLists.txt
│       ├── README.md
│       ├── partitions.csv
│       ├── sdkconfig.defaults
│       ├── main/           # app_main, router component
│       └── components/    # router, freertos_util, swarmsense_protocol
│
├── swarm_sense/
│   ├── __init__.py
│   ├── .env.example
│   ├── .gitignore
│   ├── README.md
│   ├── config.py
│   ├── config/
│   ├── datasets/
│   ├── experiments/       # model_family, comm_rounds, RD, specialist_routing, etc.
│   ├── export/            # TorchScript export, C array gen, host_smoke
│   ├── models/            # cnn1d.py, dscnn.py, mlp.py, registry.py (FLAT, no subdirs)
│   ├── protocols/
│   │   └── gossip/       # message.py, consensus.py, topology.py, simulator.py
│   └── tools/             # (tools/ removed entirely — no content)
│
├── tests/
│   ├── test_*.py (47 test files)
│   └── (no __pycache__)
│
└── (no edge_gateway/, no legacy/, no swarm_firmware/, no esp32_firmware/)
```

---

## Directory Verdict Table

| Directory | Verdict | Action |
|-----------|---------|--------|
| `edge_gateway/` | REMOVE | `rm -rf /home/appuser/SwarmSense_clean/edge_gateway/` |
| `swarm_sense/framework/` | DOES NOT EXIST | Correct — no framework/ subdir in this repo |
| `swarm_sense/experiments/hardware_projection/` | DELETE (empty) | `rmdir swarm_sense/experiments/hardware_projection/` |
| `swarm_sense/experiments/role_emergence/` | DELETE (empty) | `rmdir swarm_sense/experiments/role_emergence/` |
| `swarm_sense/models/cnn1d/` | DELETE (empty) | `rmdir swarm_sense/models/cnn1d/` |
| `swarm_sense/models/dscnn/` | DELETE (empty) | `rmdir swarm_sense/models/dscnn/` |
| `swarm_sense/models/mlp/` | DELETE (empty) | `rmdir swarm_sense/models/mlp/` |
| `swarm_sense/models/tcn/` | DELETE (empty) | `rmdir swarm_sense/models/tcn/` |
| `swarm_sense/models/tinyhar_like/` | DELETE (empty) | `rmdir swarm_sense/models/tinyhar_like/` |
| `swarm_sense/protocols/messages/` | DELETE (empty) | `rmdir swarm_sense/protocols/messages/` |
| `swarm_sense/protocols/quantization/` | DELETE (empty) | `rmdir swarm_sense/protocols/quantization/` |
| `swarm_sense/protocols/role_policy/` | DELETE (empty) | `rmdir swarm_sense/protocols/role_policy/` |
| `swarm_sense/tools/export_tflite/` | DELETE (empty) | `rmdir swarm_sense/tools/export_tflite/` |
| `swarm_sense/tools/profiling/` | DELETE (empty) | `rmdir swarm_sense/tools/profiling/` |
| `swarm_sense/tools/report/` | DELETE (empty) | `rmdir swarm_sense/tools/report/` |
| `swarm_sense/firmware/` | DELETE (empty) | `rmdir swarm_sense/firmware/` |
| `swarm_sense/export/model/weights/` | DELETE (empty) | `rmdir swarm_sense/export/model/weights/` |

---

## Minimum Safe Deletions (run these now if needed)

```bash
# Empty model subdirs
rmdir /home/appuser/SwarmSense_clean/swarm_sense/models/cnn1d/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/models/dscnn/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/models/mlp/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/models/tcn/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/models/tinyhar_like/

# Empty experiment subdirs
rmdir /home/appuser/SwarmSense_clean/swarm_sense/experiments/hardware_projection/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/experiments/role_emergence/

# Empty protocol subdirs
rmdir /home/appuser/SwarmSense_clean/swarm_sense/protocols/messages/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/protocols/quantization/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/protocols/role_policy/

# Empty tools subdirs
rmdir /home/appuser/SwarmSense_clean/swarm_sense/tools/export_tflite/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/tools/profiling/
rmdir /home/appuser/SwarmSense_clean/swarm_sense/tools/report/

# Misleading/misplaced empty firmware dir
rmdir /home/appuser/SwarmSense_clean/swarm_sense/firmware/

# Empty export subdir
rmdir /home/appuser/SwarmSense_clean/swarm_sense/export/model/weights/

# Legacy edge_gateway
rm -rf /home/appuser/SwarmSense_clean/edge_gateway/
```

All deletions are safe — no content files are being removed, only empty directories. The active code lives in flat `.py` files in the parent directories (models/, protocols/gossip/, etc.), not in these subdirectories.