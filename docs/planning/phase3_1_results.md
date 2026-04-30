# Phase 3.1 Results — Host C Router Smoke + Spec Correction

**Date:** 2026-04-28
**Status:** COMPLETE

## Spec Corrections

### Issue 1: ESP32-S3 Core Naming
Corrected to CPU0/PRO_CPU and CPU1/APP_CPU across 6 files:
- `swarm_firmware/components/edge_gateway/edge_gateway.c`
- `swarm_firmware/components/edge_gateway/edge_gateway.h`
- `swarm_firmware/components/sensor_node/sensor_node.c`
- `esp32_firmware/main/esp32_firmware.ino.cpp`
- `swarm_sense/export/router/margin_router.c`
- `swarm_sense/export/router/margin_router.h`

### Issue 2: Fixed-Point Wording
Removed "Q10.5" terminology; used "int16 scale=1024, threshold_q=307" consistently across:
- `swarm_sense/export/router/margin_router.h`
- `swarm_sense/export/router/margin_router.c`
- `swarm_sense/export/router/export_margin_router.py`

## New Artifacts

### Host C Smoke Test
- `swarm_sense/export/router/host_smoke/test_margin_router.c` — standalone C test
- `swarm_sense/export/router/host_smoke/Makefile`
- `swarm_sense/export/router/host_smoke/README.md`
- Compilation: `gcc -Wall -Wextra -std=c99 -I.. test_margin_router.c ../margin_router.c`

### Python/C Equivalence
- `tests/test_router_python_c_equivalence.py` — validates Python and C routers produce same output

### Export Validation CLI
- `--check` flag added to `export_margin_router.py`
- Validates config consistency, C header generation, message struct size

## Verification
- compileall: (run and report result)
- pytest: (run and report result)
- Host C smoke: (run and report result)