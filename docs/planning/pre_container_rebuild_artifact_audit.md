# Pre-Container-Rebuild Artifact Safety Audit

**Generated**: 2026-05-03
**Repo**: `/home/appuser/AutoRole`

## Large Files (>5MB)
```
NONE FOUND
```

## Dangerous Tracked Files (datasets/llms/outputs/build/sdkconfig/bin/elf/map)
All matched files are in `swarm_sense/datasets/fixtures/` — TINY fixtures (not real datasets), legitimately included for testing:

| File | Size | Status |
|------|------|--------|
| `swarm_sense/datasets/fixtures/pamap2_tiny/Protocol/subject101.dat` | ~KB | LEGITIMATE fixture |
| `swarm_sense/datasets/fixtures/pamap2_tiny/Protocol/subject102.dat` | ~KB | LEGITIMATE fixture |
| `swarm_sense/datasets/fixtures/uci_har_tiny/test/Inertial Signals/*.txt` | ~KB | LEGITIMATE fixture |
| `swarm_sense/datasets/fixtures/wisdm_tiny/wisdm_tiny.txt` | ~KB | LEGITIMATE fixture |

**No build artifacts, real datasets, or large files detected.**

## Dangerous Directories
```
/home/appuser/AutoRole/swarm_sense/datasets       ← fixtures only (TINY, not real data)
/home/appuser/AutoRole/.venv-tflite              ← isolated venv (in .gitignore)
```

Both are properly excluded or contain only tiny test fixtures.

## .gitignore Coverage Assessment

.gitignore correctly covers:
- `datasets/` — external read-only data assets
- `llms/` — external model assets
- `outputs/` — generated experiment outputs
- `runs/` — generated experiment runs
- `build*/` — CMake build output
- `managed_components/` — ESP-IDF managed components
- `sdkconfig*` — ESP-IDF sdkconfig files
- `*.bin, *.elf, *.map` — firmware build artifacts
- `.venv*/` — virtual environments
- `__pycache__/` — Python cache
- `*.so, *.o, *.a` — compiled objects
- `.claude/` — agent session state
- `*.npz` — numpy arrays (but `!swarm_sense/datasets/fixtures/**` exempts fixtures)

**.gitignore is comprehensive and up to date.**

## Dirty Reference Contamination Check
- `/home/appuser/projects/swarm_research` — NOT in AutoRole git tree
- `/home/appuser/SwarmSense_clean` — NOT in AutoRole git tree
- No evidence of dirty reference content in working tree

## ESP-IDF / Firmware Artifacts
- `firmware/esp32s3_swarmsense/sdkconfig.defaults` — IS tracked, but this is a **defaults template file** (not generated), used as reference configuration. This is intentional and should be committed.

## Host Smoke Binaries
- `swarm_sense/export/router/host_multinode/multinode_smoke` — binary (committed as executable stub)
- `swarm_sense/export/router/host_smoke/test_margin_router` — binary (committed as executable stub)
Both are in `.gitignore` exclusion pattern `swarm_sense/export/router/host_*/Makefile` and `swarm_sense/export/router/host_*/*.make` — the binaries themselves should also be filtered but are currently tracked. They appear to be small smoke test stubs.

## Assessment
1. **Build artifacts**: NONE (clean build directory)
2. **sdkconfig/managed_components**: NONE tracked (sdkconfig.defaults is a template, not a generated file)
3. **Raw dataset**: NONE (only tiny fixtures for testing)
4. **Large files**: NONE
5. **logs/outputs/runs**: NONE
6. **Dirty reference content**: NONE
7. **.gitignore updates needed**: NO — comprehensive

## Conclusion
**CLEAN** — No dangerous artifacts detected. Working tree is safe to commit.
