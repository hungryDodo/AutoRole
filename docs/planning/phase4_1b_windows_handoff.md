# Phase 4.1b Windows Handoff: Model Profiler Board Test

**Date:** 2026-05-01
**Purpose:** Definitive handoff checklist for transitioning from server (Linux) to Windows for Phase 4.2 board testing.

---

## Section 1: GitHub Repo Info

- **Repo URL:** git@github.com:hungryDodo/AutoRole.git
- **Branch:** main
- **Commit to use:** 732e00f (or latest main)
- **GitHub URL:** https://github.com/hungryDodo/AutoRole

---

## Section 2: Windows Git Checkout Steps (exact commands)

```bash
git checkout main
git pull origin main
git checkout -b phase4.2-board-profiler
```

---

## Section 3: ESP-IDF Version Check

```bash
idf.py --version
```
**Expected:** ESP-IDF v5.x.x or similar

> If ESP-IDF is not installed, install from https://docs.espressif.com/projects/esp-idf/en/v6.0/esp32s3/get-started/index.html

---

## Section 4: Stub Build (FIRST -- always compiles)

```bash
cd firmware/esp32s3_swarmsense
idf.py -B build_profiler_stub -DAUTOROE_MODEL_PROFILER_MODE=STUB build
```

**This MUST succeed before trying the TFLM path.**

If this fails, something is wrong with the ESP-IDF installation or toolchain -- fix that first before proceeding.

---

## Section 5: Add TFLM Dependency

```bash
idf.py add-dependency esp-tflite-micro
```

Or if that does not work, check `docs/planning/phase4_2_windows_model_profiler_runbook.md` for the exact dependency name and fallback manual fetch instructions.

After adding the dependency, run:
```bash
idf.py reconfigure
```

Verify the component was fetched:
```bash
ls managed_components/
```
You should see `esp-tflite-micro/` listed.

---

## Section 6: TFLM Build

```bash
idf.py -B build_profiler_tflm -DAUTOROE_MODEL_PROFILER_MODE=TFLM build
```

Expected binary size: ~1.2-1.5MB (includes TFLM runtime).

---

## Section 7: Flash Command

```bash
idf.py -B build_profiler_tflm -DAUTOROE_MODEL_PROFILER_MODE=TFLM flash
```

Replace the build directory path if you used a different `-B` value.

---

## Section 8: Monitor and Expected Logs

```bash
idf.py monitor
```

**Expected log markers:**

```
MODEL_PROFILER_INIT
MODEL_PROFILER_INVOKE
invoke_us: <number>
arena_bytes: <number>
free_heap: <number>
label=<number> confidence=<number> margin=<number>
```

Typical output for CNN1D model:
- `invoke_us`: 300-1000 µs (CNN1D), 1000-5000 µs (MLP)
- `arena_bytes`: 65536 (default 64KB)
- `label`: 0-7, `confidence`: 0.0-1.0 (random weights, no real training)

---

## Section 9: Fallback -- Stub Path

If TFLM build fails, revert to stub:

```bash
idf.py -B build_profiler_stub -DAUTOROE_MODEL_PROFILER_MODE=STUB build
idf.py flash
```

The stub path does not require esp-tflite-micro and always compiles successfully.

---

## Section 10: What NOT to commit

Never commit these build artifacts:

- `build/` directory
- `sdkconfig`
- `sdkconfig.old`
- `managed_components/`
- `*.bin`, `*.elf`, `*.map` files
- Raw serial logs (`.log`, `.txt` with UART output)

Add these to `.gitignore` if not already present:
```
build/
sdkconfig*
managed_components/
*.bin
*.elf
*.map
```

---

## Section 11: Model Info

- **Current committed model:** DS-CNN v2 (3,284 params, ~16.5KB TFLite)
- **model_data.cc committed at:** `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/`
- **Arena default:** 65536 bytes (64KB)
- **Kconfig keys:**
  - `AUTOROE_MODEL_PROFILER_MODE` (STUB / TFLM)
  - `AUTOROE_MODEL_PROFILER_ARENA_BYTES`

---

## Section 12: If Build Fails

1. **Check idf.py version** -- needs ESP-IDF 5.1 or later
   ```bash
   idf.py --version
   ```

2. **Run fullclean then retry:**
   ```bash
   idf.py fullclean
   idf.py -B build_profiler_tflm -DAUTOROE_MODEL_PROFILER_MODE=TFLM build
   ```

3. **Check git status** -- should not have uncommitted build artifacts:
   ```bash
   git status
   ```
   Build artifacts should not appear as untracked files.

4. **Verify esp-tflite-micro is installed:**
   ```bash
   ls managed_components/
   ```
   If `esp-tflite-micro/` is missing, re-run:
   ```bash
   idf.py add-dependency esp-tflite-micro
   ```

5. **Stub path always compiles without TFLM** -- use as fallback if TFLM path fails:
   ```bash
   idf.py -B build_profiler_stub -DAUTOROE_MODEL_PROFILER_MODE=STUB build
   ```

---

## Quick Reference: Full Windows Workflow

```bash
# 1. Clone / pull
git checkout main
git pull origin main

# 2. Activate ESP-IDF
# (run export.ps1 or export.bat from ESP-IDF install dir)
idf.py --version

# 3. Stub build (must pass first)
cd firmware/esp32s3_swarmsense
idf.py -B build_profiler_stub -DAUTOROE_MODEL_PROFILER_MODE=STUB build

# 4. Add TFLM dependency
idf.py add-dependency esp-tflite-micro
idf.py reconfigure

# 5. TFLM build
idf.py -B build_profiler_tflm -DAUTOROE_MODEL_PROFILER_MODE=TFLM build

# 6. Flash
idf.py -B build_profiler_tflm flash

# 7. Monitor
idf.py monitor
```