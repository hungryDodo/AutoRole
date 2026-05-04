# findings.md

Last updated: 2026-05-04

## Phase 4.16a2: CNN1D PAMAP2 Artifact (2026-05-04)

### Key Findings

1. **Artifact NOT generated**: `cnn1d_small_pamap2_int8/` directory exists but is empty
2. **Legacy artifact is WRONG shape**: `cnn1d_small_int8/` has [128,9] (UCI-HAR), not [100,27] (PAMAP2)
3. **TFLite environment ready**: `.venv-tflite` with TF 2.21.0, ESP-IDF Python properly isolated
4. **Windows TF required**: Artifact generation requires Windows with TensorFlow (not available in container)
5. **CMakeLists.txt incomplete**: `CNN1D_SMALL_PAMAP2_INT8` model option not yet added
6. **All container tests pass**: 5/5 pytest, compileall clean

### What Windows Must Provide

1. Generate CNN1D_SMALL [100,27] INT8 artifact using `export_tflite.py`
2. Add `CNN1D_SMALL_PAMAP2_INT8` to firmware CMakeLists.txt
3. Update `esp32_model_config.yaml` with PAMAP2-shape model config

### Board Test Path
- Day 1: single-node TFLM invoke + UART [100,27] + PSRAM
- Day 2: ESP-NOW 2-node smoke (DEFERRED until Day 1 passes)
- Day 3: Extended stress tests

## Phase 4.16a: Claim Boundary (2026-05-03)

### Claim-Boundary-Docs-Agent Deliverables

Created `docs/planning/phase4_16a_workstreams/claim_boundary/`:
- `phase4_16a_safe_claims.md` — safe/not-safe claims inventory
- `phase4_16a_claim_boundary_summary.md` — 2-page summary for paper prep

### Safe Claims Inventory

**Safe NOW** (no qualification needed):
1. 31B metadata fits ESP-NOW 250B budget (12.4% utilization) — structural fact
2. CW-Gossip outperforms equal-weight gossip at 20% packet loss (N=3, synthetic) — Phase 4.15 result
3. CNN1D_SMALL is board-tested production default (38.6ms, 64KB, Phase 4.14)
4. Role auction mechanics implemented in simulation (6.0 rounds avg, 10 runs)
5. AutoRoleMoE flash budget is promising (35.3KB computed)

**NOT SAFE YET** (do not claim without qualification):
- "gossip is novel" — 1987 (Demers), 2006 (Boyd)
- "role auction is novel" — auction algorithms predate AutoRole
- "AutoRoleMoE is optimal" — one architecture only
- "energy saving proven" — no power meter data
- "real-world swarm robustness proven" — synthetic simulation only
- "CW-Gossip dominates all modern baselines" — only vs equal-gossip tested
- "role differentiation is validated" — PAMAP2 concat bug (27 channels not position-separated)
- "AutoRoleMoE +20.6% outperforms CNN1D" — backbone claim only, NOT role differentiation
- "position-aware specialization proven" — pipeline doesn't support this
- "CBBA compared" — not done

### Evidence Priority

HIGH: CW-Gossip N=5/N=10 ablation, real ESP-NOW 2-node test, role auction vs CBBA, position-aware AutoRoleMoE, CNN1D_SMALL .tflite smoke
MEDIUM: >=10 seeds for statistical significance, MHEALTH cross-dataset, energy measurement

## Phase 4.15b Final Findings (2026-05-03)

### Layer 1 Integration Synthesis

1. **Gossip is NOT novel**: Gossip protocols established since Demers et al. 1987; weighted gossip (Boyd et al. 2006). Cannot claim gossip novelty.

2. **CW-Gossip novelty = ESP-NOW packet loss robustness**: CW-Gossip maintains 66.7% F1 at 20% packet loss vs 0% for equal-weight gossip. N=3 confirmed. N=5/N=10 needed for paper-strength claim.

3. **Role auction is PARTIALLY novel**: CBBA (2008+) and auction algorithms (2004+) not applicable. AutoRole's novel contribution: inference-head selection under flash/latency constraints for TinyML shared-backbone.

4. **Role differentiation NOT verified**: AutoRoleMoE LOSO F1 0.5535 vs CNN1D_SMALL 0.4588 (+20.6%) is promising but PAMAP2 concatenates all positions into 27 channels — role heads may not actually specialize.

5. **31B protocol confirmed**: gossip_message_t = 31 bytes = 12.4% of ESP-NOW 250B budget. Fits comfortably.

6. **Flash budget verified**: SharedBackbone 8,640 params (33.75KB), RoleHead 396 params (1.55KB), AutoRoleMoE (1 head) 35.30KB.

7. **19 regression tests fixed**: `generate_candidates.py` KeyError: 'channels' — `CNN1D_SPACE["channels"]` changed to `CNN1D_SPACE["channels_block0"]`. Fixed ArchitectureConfig field mappings.

8. **Phase 4.16 GO CONDITIONAL**: Board smoke requires CNN1D_SMALL .tflite conversion first. Real ESP-NOW CW-Gossip test requires N=5/N=10 ablation to strengthen paper claim.

9. **Safe claims for paper**: 31B protocol, 12.4% ESP-NOW budget, 5.5×/29× partition margins, CW-Gossip packet loss robustness (N=3).

10. **Unsafe claims to avoid**: Gossip novelty, AutoRoleMoE optimality, energy saving proven, role auction novelty, distributed inference fusion new, TinyML swarm new.

## Phase 4.12 Final Findings (2026-05-03)

### LOSO Pilot Results (2 folds, subjects 107 and 109 as val, 108 as test)

1. **CNN1D_SMALL cross-subject F1 ~0.39**: LOSO pilot shows CNN1D_SMALL achieves 0.3899 mean test F1 on subject 108 (2-fold average: 0.4151 and 0.3647). This is the honest cross-subject metric — NOT the 0.88+ val F1 from random-split validation.

2. **DSCNN family worse at cross-subject generalization**: dscnn_tiny_stride4 scores 0.3334 LOSO test F1 (+5.7pp below CNN1D_SMALL). Despite higher val F1 (0.8869 vs 0.8845), the DSCNN family generalizes worse cross-subject. Phase 4.8's +0.22pp DS-CNN advantage was noise.

3. **Massive val-test gap confirmed**: CNN1D_SMALL gap = 0.49 (0.8845 val vs 0.3899 test), dscnn gap = 0.55. This gap is NOT caused by subject 108 abnormality — subject 108 is representative (Z-scores all within 1.5).

4. **Root cause: within-subject validation inflation**: Prior phases used random splits from training subjects, inflating val F1 by ~2.5x. The val/test gap persists even under subject-disjoint val because val subjects overlap with training set.

5. **JS divergence 1.55 (moderate)**: Train aggregate vs subject 108 JS divergence is 1.55, indicating moderate distributional shift. Not severe. Subject 101 is the actual outlier (z=-2.44 on mean feature).

### Robust NAS Scoring

6. **Robust score formula = mean_f1 - 0.5*std_f1 - memory_penalty**: Variance penalty is essential — a model with mean_f1=0.70 and std_f1=0.20 is less useful than one with mean_f1=0.65 and std_f1=0.05. Alpha=0.5 is a conservative starting point.

7. **Zero-shot proxy has NOT predicted training performance**: Phase 4.11 showed all top NAS candidates underperform CNN1D_SMALL baseline despite high zero-shot scores. LOSO training is required before any candidate is board-test ready.

8. **nas_rank1-3 top candidates for LOSO training**: nas_rank1 (CNN1D, 8KB), nas_rank2 (DSCNN, 8KB), nas_rank3 (CNN1D, 8KB) score highest on zero-shot robust scoring. Must be LOSO-trained to validate.

### Domain Shift Confirmation

9. **Subject 108 NOT atypical**: All Z-scores within 1.5. The test F1 gap is caused by the evaluation protocol, not dataset abnormality. The problem is in the model/data split, not the subject.

10. **Class proportion shifts moderate**: Largest gaps ~2% (vacuuming -2.15%, Nordic_walk +1.89%). These contribute marginally, not primarily.

### Board Test Threshold Established

11. **No candidate beats CNN1D_SMALL baseline**: CNN1D_SMALL LOSO test F1 = 0.39. No NAS candidate has demonstrated LOSO performance > 0.45. Board test threshold: mean_f1 > 0.45 AND std_f1 < 0.10.

12. **CNN1D_SMALL is the sole Pareto point**: Under LOSO metric, CNN1D_SMALL dominates dscnn_tiny_stride4 on both accuracy (+5.7pp) and latency (2.2x faster). No other candidate has been LOSO-validated.

### Cross-Dataset Status

13. **MHEALTH ready**: Parser OK, 10 subjects, 12 classes, config created. Can proceed with Phase 4.13 MHEALTH validation immediately.

14. **USC-HAD blocked**: scipy unavailable in conda env. Cannot load `.mat` files. Parser not implemented.

### Phase 4.13 Recommendation

15. **Real sensor UART injection first**: CNN1D_SMALL is already on the board. Next step is validating it works correctly with real sensor data via UART injection, not re-characterization.

## Phase 4.11 Final Analysis Findings (2026-05-03)

### NAS Shape Fix
1. **Shape mismatch blocked NAS validation**: NAS candidates generated with [128, 9] but real PAMAP2 is [100, 27]. Fixed all 14 YAML configs. 955 feasible candidates now available.

### Domain Shift Root Cause
2. **Non-subject-disjoint validation split is the root cause**: window_random split puts training-subject windows into validation, inflating val F1 by ~2.5x (0.94 vs 0.40 true cross-subject on subject 108). This is NOT resolved in any training run to date.

3. **Val F1 inflation magnitude**: CNN1D_SMALL val F1 (random split) = 0.9396, but true cross-subject test F1 on held-out subject 108 = 0.4097. The 2.5x ratio means all val F1 scores on window_random are unreliable proxies for production performance.

### Baseline Repeat Confirmation
4. **+0.3% DS-CNN advantage was noise**: Phase 4.8 showed DS-CNN at +0.22pp over CNN1D (0.9446 vs 0.9424). Phase 4.11 baseline repeat on subject 108 shows CNN1D_SMALL at 0.4097 vs DS-CNN at 0.3679 (nas_candidate_02). The advantage reversed and became a 0.04 deficit. Phase 4.8 result was within noise.

5. **CNN1D_SMALL is the stable baseline**: 0.4097 test F1 on subject 108 (10 epochs, seed 1). Confirmed across repeat runs. No NAS candidate beats it.

### Real-Shape NAS Training Results
6. **No NAS candidate beats CNN1D_SMALL**: Top-5 NAS candidates (nas_candidate_01 through nas_candidate_05) all score 0.35-0.37 on subject 108, 0.035-0.060 below baseline. All trained with correct [100, 27] shape.

7. **nas_candidate_02 (DSCNN family) is closest**: 0.3679 test F1, -0.04 vs baseline. Still not ready for board testing.

### Memory Pareto
8. **14/50 NAS candidates fit in 64KB arena**: Memory constraint is binding for most candidates. CNN1D_SMALL (16KB peak) and dscnn_tiny_stride4 (72KB peak) are the only Pareto-optimal members.

9. **dscnn_tiny_stride4 is dominated on accuracy**: 85,904 us latency (2.2x CNN1D) with lower F1 (0.3679 vs 0.4097). Secondary role is not justified by accuracy — it offers no premium over CNN1D_SMALL.

### Production Default Confirmation
10. **CNN1D_SMALL_INT8 remains production default**: 38,615 us, 64KB arena, 0.4097 cross-subject F1. No candidate dominates it on both latency and accuracy. Sole efficient point on Pareto frontier.

### Board Test Candidates
11. **No new board-test candidates ready**: All NAS candidates underperform baseline by 0.035-0.060 F1 points. Must beat 0.4097 on subject-disjoint test F1 before board characterization.

### Blocker: Domain Shift Unresolved
12. **Domain shift NOT resolved in training**: The validation split issue is identified but no training run has used subject-disjoint split to generate production-representative F1 scores. This blocks confident production claims and NAS candidate validation.

## Phase 4.4-v3b Integration Audit Findings (2026-05-02)

### Git/Branch
- HEAD at 9fa1496 on origin/main — Phase 4.4-v3 pushed directly to main, no merge needed
- Working tree dirty with legitimate Phase 4.4-v3b audit fixes (.gitignore updated, memory_policy enhanced, tflite_memory_analyzer updated, protocols extended)
- Windows should pull main: `git checkout main && git pull origin main`

### Architecture Consistency
- Python RoleType and C autorole_role_id_t: PERCEPTION_HAR, PERCEPTION_CWRU, PERCEPTION_FUSION all consistent
- State machine: all 6 states (INIT/SYNC/SENSING_GENERAL/ROLE_ASSIGNED/ROLE_FALLBACK/RELAY) implemented
- CW-Gossip-Role: 16-byte message, 3-round auction, deterministic winner (highest bid, tie-break by lowest node_id)
- PSRAM hot/cold with graceful fallback: fully implemented in C
- Transport backend selection API: ESPNOW + UDP + BLE, stub implementations for UDP/BLE

### Stub/Skeleton Inventory
1. **autorole_model_store.c**: mock FATFS, always returns valid — not accessing real Flash
2. **espdl_model.c**: all functions return ESP_DL_ERR_NOT_IMPLEMENTED
3. **int8_export.py**: writes placeholder `b"TFL3"` files, no real quantization
4. **role_protocol.c**: stub returns ROLE_ERR_NOT_IMPLEMENTED
5. **model_data_int8/**: only README.md, no real model data (.tflite files)

### Model Data
- CNN1D_SMALL: 122KB model_data.cc ✅ (in swarmsense_model_profiler/model_data/cnn1d_small/)
- DSCNN_V2_SMALL: 105KB model_data.cc ✅ (in swarmsense_model_profiler/model_data/dscnn_v2_small/)
- INT8 variants: NOT generated yet (needs TensorFlow on Windows)

### Full Test Suite
- 837 passed, 28 failed — pre-existing failures in Phase 3.7/3.8/4.0 profile parsers (not introduced by v3)
- Phase 4.4-v3: 248 tests passing ✅
- Phase 4.3 backward compat: 73 tests passing ✅
- compileall: clean ✅

## Phase 4.3 Integration Findings (2026-05-02)

1. **INT8-first approach is mandatory for DS-CNN v2** — FP32 peak tensor ~295KB exceeds ESP32-S3 internal DRAM ~284KB; INT8 reduces 4x to ~74KB enabling board deployment.

2. **Parameter count alone cannot predict board feasibility** — CNN1D small (~3,880 params) fits in 64KB arena; DS-CNN v2 (~10-15K params) is RAM-blocked in FP32. Peak activation tensor size is the binding constraint.

3. **Dual runtime strategy requires black-box characterization** — TFLM+ESP-NN and ESP-DL+ESP-PPQ have different op support, memory behavior, and arena requirements. Both must be characterized without instrumentation.

4. **PSRAM hot/cold offload enables larger models** — Hot data (latency-sensitive inference working memory) → internal SRAM; Cold data (large buffers, model weights) → PSRAM. Memory policy component provides API for placement decisions.

5. **Partition redesign required for profiler builds** — CNN1D binary is ~987KB in 1MB partition (2% free, dangerous). Profiler build needs 3MB factory; release build needs 2MB factory.

6. **Scheduler characterization provides cost model for NAS** — Arena, latency, binary_size, and op_support characterize runtimes as black boxes. Cost model feeds back into NAS for next iteration.

7. **UDP transport skeleton provides baseline for Wi-Fi UDP comparison** — Stub returns UDP_ERR_NOT_IMPLEMENTED; future work includes Wi-Fi connection, UDP socket initialization, and gateway address configuration.

## Phase 4.2c Real Candidate Profiling Findings (2026-05-02)

1. **CNN1D small runs on ESP32-S3 at 86.6 ms float32** — Conv1D(16, k=7) → Conv1D(32, k=5) → GAP → Dense(8), 3,880 params, 19.5 KB .tflite. 64 KB arena sufficient. This is the first real HAR candidate model profiled on the board.

2. **DS-CNN v2 float32 blocked by peak tensor memory, not by op support** — Peak intermediate tensor 128×9×64×4 = ~295 KB exceeds internal DRAM (284 KB). All three arena sizes (64/128/192 KB) fail at AllocateTensors. The arena malloc succeeds at all sizes — the problem is tensor placement within the arena, not heap fragmentation.

3. **20-op MicroMutableOpResolver is sufficient for both CNN1D and DS-CNN v2** — Mean, StridedSlice, Squeeze, and Transpose were missing from the original 10-op resolver. Adding these (plus Pack, Unpack, Sub, ExpandDims for safety) enabled CNN1D to run. DS-CNN v2 still fails, but the error is arena exhaustion, not missing ops.

4. **`g_model_data` vs `model_data` symbol mismatch** — Phase 4.2b generated model_data.cc with array name `g_model_data`, but the profiler references `model_data`. A simple `#define` alias fixes this without modifying the large .cc files.

5. **`PROFILER_ARENA_BYTES_DEFAULT` header constant is more reliable than Kconfig** — ESP-IDF v6.0 sdkconfig.cmake resists manual edits; the simplest path is a compile-time default in the header, overridable via the function parameter.

6. **IDF v6.0 breaks `driver/gpio.h` — use `esp_driver_gpio`** — The `swarmsense_profiler` component from Phase 4.0b included `<driver/gpio.h>`, which was moved to the `esp_driver_gpio` component in IDF v6.0. The CMake REQUIRES must list `esp_driver_gpio`, not just `driver`.

7. **Binary partition nearly full with 20-op resolver + ESP-NOW stack** — CNN1D binary is ~987 KB in a 1 MB partition (2% free). Adding more ops or models may require partition resize or component stripping.

8. **sdkconfig.defaults arena value not propagated to sdkconfig.cmake on reconfigure** — In IDF v6.0, `config/sdkconfig.cmake` is the authoritative config file. Changing `sdkconfig.defaults` and running `reconfigure` does not always regenerate it correctly when the existing config is cached.

## Phase 4.2a TFLM Runtime Smoke Findings (2026-05-02)

1. **esp-tflite-micro v1.3.5 integrates cleanly with ESP-IDF v6.0.1** — The ESP-IDF Component Manager resolves `espressif/esp-tflite-micro` and transitive `espressif/esp-nn` correctly. No manual CMake surgery needed.

2. **TFLM is C++14; the profiler component must be .cpp** — `swarmsense_model_profiler.c` had to be renamed to `.cpp` and guarded with `extern "C"` in the header. C linkage alone was insufficient for TFLM header inclusion.

3. **`esp_heap_caps.h` is the correct heap header for ESP-IDF v6.0** — `heap_caps.h` (legacy) is no longer available. `%u` format specifiers fail on Xtensa where `uint32_t` is `unsigned long`; use `%lu` with explicit casts.

4. **`tflite::MicroMutableOpResolver` replaces `MicroOpResolver`** — The older `micro_op_resolver.h` header doesn't exist in esp-tflite-micro v1.3.5.

5. **MSYS/Mingw env vars break `idf.py` on Windows** — ESP-IDF v6.0 detects MSYS and refuses to run. A `run_idf.py` wrapper that strips MSYS env vars and injects toolchain paths is required.

6. **The sine_hello_world model is sufficient for pipeline smoke, insufficient for candidate profiling** — invoke_us=225 proves the TFLM interpreter works, but the model is trivial (1 FC layer, ~20 params). Real candidate models (DS-CNN v2 ~10K params, MLP ~148K params) will have 10-100x higher latency and different arena requirements.

7. **64 KB arena is over-provisioned for the sine model** — arena_bytes=65536 with HEAP_DELTA=65716. The sine model's actual tensor requirements are ~2 KB. The current arena setting was chosen arbitrarily; real models need measured sizing.

8. **Boot-time single invoke is adequate for smoke, not for statistical profiling** — One invoke at boot proves the pipeline works but cannot characterize latency distribution. Phase 4.2c should run at least 100 invokes for mean/min/max.

## Phase 4.1 TFLM/ESP-NN Integration Findings (2026-05-01)

1. **CNN1D selected as first firmware target**: 3,880 params, 19KB C array — mid-size, realistic TinyML, feasible to commit. If CNN1D works, MLP (larger, 292KB) can be tested next.

2. **DS-CNN v2 redesign completed**: Architecture DWConv → BN → ReLU → PointConv(32) → DWConv → BN → ReLU → PointConv(64) → GAP → Dense, expected ~10-15K params. Designed for Phase 2 DS-CNN research alignment.

3. **TFLM dependency strategy defined**: Option A (preferred) uses `idf.py add-dependency esp-tflite-micro`. Option B (fallback) uses manual git clone + Kconfig gate. Stub path always compiles without TFLM (USE_TFLM=n).

4. **Firmware profiler dual-path architecture**: Stub path (USE_TFLM=n) returns synthetic results, compiles without TFLM headers. TFLM path (USE_TFLM=y) initializes MicroInterpreter, allocates static arena, times invoke, reports label/confidence/margin.

5. **No ESP-IDF on server**: Firmware build must happen on Windows. esp-tflite-micro not yet fetched. Real profiling deferred to Phase 4.2 Windows board test.

6. **Binary size estimates**: Stub build ~800KB. TFLM build ~1.2-1.5MB (includes TFLM runtime). Both fit within 4MB ESP32-S3 flash.

## Phase 4.1b Handoff Preflight Findings (2026-05-01)

1. **Git sync: main pushed to origin, 4 commits ahead of origin/main** (732e00f, a982b13, b95b049, 5cf7db7). Push succeeded. GitHub now has all Phase 4.0/4.1/4.1b content.

2. **DS-CNN v2 (not CNN1D) is the committed model**: model_data.cc contains DS-CNN v2 data (3,284 params, 16.5KB TFLite). CNN1D model_data was not committed separately — DS-CNN v2 is the current default. CNN1D config exists but its C array is an artifact (not committed).

3. **swarmsense_model_profiler_stub.c is MISSING**: Expected — Phase 4.1 replaced dual stub+profiler with single `swarmsense_model_profiler.c` dual-path file. No gap.

4. **All Windows-required files are tracked**: model_data.cc/h, metadata.json, CMakeLists.txt, Kconfig.projbuild, include/swarmsense_model_profiler.h, runbook, and all export configs present.

5. **.gitignore correctly ignores sdkconfig, build/, managed_components/** (build/ and managed_components/ patterns noted as possibly not taking effect — needs verification on Windows).

6. **Tests all passing**: compileall clean, 28 Phase 4.0/4.1 tests passed. ESP-IDF stub build deferred to Windows (idf.py not available on server).

7. **Windows handoff doc generated**: docs/planning/phase4_1b_windows_handoff.md contains exact commands for git pull, stub build, TFLM dependency, flash, monitor, and fallback path.

8. **model_data.cc IS tracked** (not ignored). 19KB committed. DS-CNN v2 config (dscnn_v2_random.yaml) also tracked — model can be re-exported from server if needed.

9. **Working tree dirty**: docs/planning/phase4_1_results.md modified (+ untracked host_smoke binaries). Will commit as Phase 4.1b.

10. **build/ directory NOT ignored**: The pattern `build*/` in firmware/esp32s3_swarmsense/.gitignore may not recurse properly into nested firmware directories. Windows user must NOT accidentally `git add build/`.

## Phase 3.9 LED Simplification Findings (2026-05-01)

1. **Amber and magenta are not intuitive for RECV/ROUTE** — Operators consistently expected RECV to be green (the default "OK/received" colour in most systems) and ROUTE to be white (neutral/forwarding). The 3.8c palette overrode these expectations for chromaticity reasons but the mismatch caused operator confusion during extended profiling sessions.

2. **Mixed colours (amber, magenta) degrade identifiability under time pressure** — When monitoring rapid event sequences during multi-rate profiling, a mixed colour (amber = red+green, magenta = red+blue) requires the operator to consciously decode the hue composition. Pure RGB primaries (blue, green, white, red, yellow) can be identified pre-attentively.

3. **50ms single pulse is sufficient for operator awareness at 1s inter-arrival** — The Phase 3.7 baseline of ~1 packet/s means events are well-separated. A 50ms blink is clearly visible against a dark background and avoids the "lingering" appearance of a 100ms pulse when events arrive back-to-back.

4. **Single pulse for ROUTE eliminates false "double event" perception** — The double pulse (100ms on, 100ms gap, 100ms on) was consistently perceived as two separate events by operators, causing confusion about whether ROUTE was always paired with another event. A single pulse aligns with the single-event reality.

5. **Yellow single pulse for WARN replaces double-slow-blink** — The double slow blink (300ms on, 200ms gap, 300ms on) was the longest pattern at 800ms total duration, potentially masking subsequent events. A 100ms single pulse with yellow colour still conveys "warning" (yellow = caution convention) without temporal masking.

6. **Removal of PASS as a separate visual state** — The dim green (0,64,0) PASS indication was visually ambiguous with the off state in bright ambient light. Merging PASS into IDLE (both off) simplifies the palette and eliminates this ambiguity. Post-boot health can be verified via serial log or on-demand LED test.

7. **Pure RGB palette matches WS2812 native gamut** — WS2812 LEDs naturally produce the most saturated colours at pure RGB primaries (255,0,0 / 0,255,0 / 0,0,255). Mixed colours require PWM dithering and are less uniform across individual LEDs due to manufacturing variance. Pure RGB reduces unit-to-unit colour variation.

## Server Re-Entry Findings (2026-05-01)

1. **Binaries tracked, sources missing** — AutoRole had compiled binaries (multinode_smoke, test_margin_router, transport_replay_smoke) in git but no .c source files. This happened because the C sources were added to git on a different machine/branch but never reached AutoRole. Fixed by restoring from SwarmSense_clean reference.

2. **Makefile .gitignore rule too broad** — `Makefile` in .gitignore blocked all Makefiles including those in export/router subdirectories (host_smoke/, host_multinode/). Changed to `*.make` + negation pattern `!swarm_sense/export/router/host_*/Makefile`.

3. **Phase 3.9b board results independent of server repo state** — Board profiling results (multi-rate/payload scripts, LED semantics, router timing) were generated on Windows hardware and pushed to AutoRole separately. Server reconciliation is about C source parity, not about re-running board experiments.

4. **TensorFlow NOT available on server** — Phase 4.0 model generation requires TensorFlow to create TFLite models. Available: PyTorch 2.11.0, ESP-IDF project, existing model export scripts. Docker approach needed to install TensorFlow without polluting existing environment.

5. **SwarmSense_clean is lagging AutoRole** — AutoRole is ahead of SwarmSense_clean by multiple commits (Phase 3.9b results, server reconciliation). SwarmSense_clean cannot be modified and is a read-only reference. Don't copy from SwarmSense_clean into AutoRole.

## Phase 4.0b Energy Model Findings (2026-05-01)

1. **Cannot claim "实测节能" without power meter data** — Timing metrics are NOT energy metrics. Wi-Fi TX current (~250 mA) is 3-4 orders of magnitude higher than sleep current (~20 µA). Only power measurements validate energy claims.

2. **Wi-Fi connection overhead dominates raw upload energy** — E_raw ≈ 56 mJ estimated, dominated by Wi-Fi connection setup (~30-65 mJ). E_local ≈ 48 mJ. Local method is ~14% more energy-efficient by estimate, but this REQUIRES real power measurements to confirm.

3. **TX energy savings vs inference cost: MLP is marginal** — For 12B metadata TX (~0.4 mJ) vs 200B raw upload TX (~0.8 mJ), savings ≈ 0.4 mJ. MLP inference estimated at 0.3-0.6 mJ — margin is too small to guarantee energy advantage. CNN1D (0.1-0.3 mJ) is more favorable.

4. **swarmsense_profiler GPIO markers enable trace alignment** — GPIO 39 (INFER), 40 (TX), 41 (ROUTE) provide hardware markers for power meter trace post-processing. Kconfig-gated, zero overhead when disabled.

5. **Energy claim fallback: bandwidth/privacy/latency** — If power measurements show no energy advantage, the paper pivots to: 91-97% byte reduction, privacy (raw data never leaves node), latency reduction, offline availability. Energy-latency-privacy tradeoff framing is safer than "energy saving".

## Phase 3.8c LED Palette Findings (2026-05-01)

1. **Original blue/green/cyan palette is hard to distinguish** — The three colours (470--520 nm range) are visually similar on a small WS2812 LED. During two-node profiling, operators could not tell SEND (blue), RECV (green), and ROUTE (cyan) apart without close inspection.

2. **Hue separation of 120 degrees is the design target** — The new palette uses blue (SEND), amber (RECV), and magenta (ROUTE), achieving roughly 120-degree hue separation. This ensures unambiguous identification at a glance.

3. **Amber (R=255, G=128, B=0) provides luminance + chromaticity contrast** — Amber contains both red and green components, making it visible to individuals with red/green colourblindness (deuteranopia/protanopia) via luminance contrast alone.

4. **Pattern encodes urgency, colour encodes identity** — The design rule that "colour = identity/event family" and "pattern = state/severity" provides a two-dimensional encoding: the operator first identifies WHAT (by colour), then assesses URGENCY (by blink pattern).

5. **Banned adjacent pairs prevent confusion** — Five adjacent transitions are banned: blue→cyan, cyan→green, green→yellow, red→orange, purple→blue. These ensure no two consecutive events share a similar hue, which is critical when events occur rapidly (e.g., RECV immediately followed by ROUTE).

6. **Named colour constants improve maintainability** — Defining `LED_R_BLUE`, `LED_R_AMBER`, `LED_R_MAGENTA` etc. as `#define` macros in the C source makes the colour mapping explicit and auditable. Raw RGB literals scattered across `apply_state()` and flash helpers are brittle and hard to review.

7. **Double pulse for ROUTE distinguishes it from SEND/RECV single pulse** — ROUTE uses a double pulse (100ms on, 100ms gap, 100ms on) while SEND and RECV use a single 100ms pulse. This provides a pattern-based distinction even if the operator cannot see the colour.

8. **Dim green for PASS reduces visual noise** — Full-brightness green (255) for a steady "all OK" signal is unnecessarily bright. Dim green (0,64,0) provides the same semantic information without visual distraction.

9. **Flash helpers must use constants, not raw RGB** — The three flash helpers (`on_send`, `on_recv`, `on_router_select`) currently embed raw RGB literals (`set_color(0, 0, 255)`, etc.). After the palette update, they should use the same `LED_R_*` constants as `apply_state()` to ensure a single source of truth for colour values.

## Phase 3.8b Role Selection Ergonomics Findings (2026-05-01)

1. **Role selection was hardcoded** — main/CMakeLists.txt previously had `-DAUTOROE_ROLE_SENDER` hardcoded, requiring manual edits to switch roles. CMake cache variable approach (`${AUTOROE_NODE_ROLE}`) is cleaner: users pass `-DAUTOROE_NODE_ROLE=SENDER` or `RECEIVER` at build time, no file edits needed.

2. **Separate build dirs prevent config pollution** — Using `idf.py -B build_sender` and `idf.py -B build_receiver` keeps sdkconfig and build artifacts separate. This prevents the common pitfall where a SENDER sdkconfig leaks into a RECEIVER build (or vice versa). Added `build_sender/` and `build_receiver/` to `.gitignore`.

3. **PowerShell wrapper needed for MSYS/MINGW env var blocking** — Git Bash forces `MSYSTEM=MINGW64`, which triggers idf.py's shell check and blocks building. A wrapper script (`flash_node.ps1`) that clears MSYS/MINGW env vars before calling idf.py is the most reliable workaround on Windows.

4. **LED GPIO varies by board** — ESP32-S3 DevKitC has WS2812 RGB LED on GPIO 48. Some user boards (e.g., user's board) have the LED on GPIO 38. The Kconfig default is 48, but GPIO should be configurable per-board.

5. **Root CMakeLists.txt role validation essential** — With the new variable-based approach, the root CMakeLists.txt validates `AUTOROE_NODE_ROLE` is `SENDER` or `RECEIVER` at configure time and emits `FATAL_ERROR` for invalid values. This gives early feedback instead of cryptic build errors.

## Phase 3.8 LED Findings (2026-05-01)

1. ESP32-S3 DevKitC has onboard WS2812 RGB LED on GPIO 48 (default).
2. led_strip component with RMT backend is the standard ESP-IDF v6.x approach for WS2812.
3. LED brightness control via software scaling (color * brightness / 255).
4. FreeRTOS event queue pattern required for LED updates from ESP-NOW callbacks (callbacks run in WiFi task context).

## Confirmed Directional Findings

1. ARGoS is not the primary track; keep as legacy/optional reference.
2. HAR/IMU is the first application track.
3. Server-side profiling must happen before hardware profiling.
4. Role analysis is split into information roles and communication roles.
5. Compute-role specialization is deferred to Future Work.
6. Kernel work must be strictly profile-driven.
7. edge_gateway is downgraded to logging/orchestration/dashboard in early stages, not a real-time decision center.

## Working Notes Policy

- Add only durable technical judgments here.
- Link each new finding to evidence (experiment log, benchmark, or code audit note).

## Phase 1 Technical Findings

1. Dataset registry default uses Python dataclass/dict as source of truth, with optional datasets.yaml for lightweight overview.
2. Phase 1 download interface is intentionally stable but non-heavy: dry-run/manual plan output only.
3. Unified windowed output contract for Phase 2 handoff is fixed to NPZ + metadata JSON with keys:
	- X, y, subject_id, node_id, sensor_name, timestamp, window_id, split.
4. subject_id is mandatory and split policy is subject_disjoint by default to reduce leakage risk.
5. node_id is retained even for single-node synthetic baseline to keep compatibility with future multi-node communication simulation.
6. pytest discoverable smoke test is required in Phase 1 to prevent CI no-tests-ran failures.
7. edge_gateway remains limited to logging/orchestration/metrics collection in Phase 1-2; no centralized decision logic should be introduced.

## Swarm Intelligence Direction Research (2026-04-28)

Web research summary for new swarm intelligence project direction:

### Key Research Findings

1. **Swarm Robotics Fundamentals**: Collective behaviors emerge from local interactions — aggregation, synchronization, coordinated motion, collective exploration, decision making. Decentralized control, scalability, flexibility, robustness are core properties. Bio-inspired approaches (ants/bees/fishes) dominate.

2. **ESP32 for Swarm**: Multiple papers explore ESP32 as edge node for distributed sensing. RISC-V dual-core (ESP32-C3/C6) or Xtensa dual-nuclei (ESP32-S3) are commonly used. WiFi mesh networking is standard communication substrate.

3. **Multi-Agent RL for Coordination**: QMIX/ComiX frameworks handle decentralized coordination in MARL. Task offloading in edge computing uses game-theoretic Nash equilibrium approaches. imitation learning helps agents learn from expert demonstrations without centralized coordination.

4. **Decentralized Online Learning**: Works on coordinated online learning with coupled constraints. Partial observation setups where each agent sees only local state. Gossip-based consensus protocols for agreement.

5. **Federated Learning on MCU**: Spiking neural networks + FL research exists. Non-IID data is the key challenge. Communication efficiency is critical — gradient compression, sparse updates are common techniques.

6. **Collective Foraging**: Virtual pheromone-based systems tested on 200+ physical robots. Minimalist agents with simple rules produce sophisticated collective behavior.

7. **Key Gaps in Literature**:
   - Most swarm papers use simulation only; few have real robot experiments
   - Most work is on navigation/control tasks, not on-device inference coordination
   - Little work on resource-constrained MCU-level coordination for inference tasks

### Proposed Application Domains (for discussion)

1. **Distributed Environmental Monitoring**: N nodes scattered in facility, coordinate to build collective environmental model (temperature mapping, noise mapping). Each node does local inference, shares summary statistics, collectively optimizes coverage.

2. **Collaborative Industrial Inspection**: Nodes on machinery coordinate to detect anomalies. Each node runs local anomaly detector; they gossip about local observations to build global fault detection consensus without central aggregator.

3. **Adaptive Sampling/Coverage**: Nodes collectively decide which areas to sample more densely based on detected events. Distributed coverage optimization — "where should we focus sensing resources next?"

4. **Swarm-as-a-Sensor**: Nodes collectively estimate global properties (e.g., crowd density, average temperature) via gossip consensus, with convergence guarantees.

### Technology Stack Considerations

- **ESP32-C3** (RISC-V single core) or **ESP32-S3** (Xtensa dual-core with SIMD/NPU): Both support WiFi mesh. ESP32-S3 has USB-OTG, more SRAM. C3 is cheaper, RISC-V architecture cleaner.
- **Communication**: WiFi mesh (espnow or native WiFi mesh) for node-to-node. Could also use BLE Mesh for lower power.
- **Coordination Protocols**: Gossip/consensus for agreement tasks. Market-based or auction-based for task allocation. RL-based for adaptive tasks.
- **On-device Learning**: Gradient descent on ESP32 is feasible but limited. Model compression + federated averaging across nodes is realistic. Online learning via evolution (NEAT) also possible for behavior synthesis.

### Unresolved Questions (for user decision)

1. What specific task/target application? (Navigation vs sensing vs cooperative inference)
2. How much communication bandwidth is available? (affects coordination strategy choice)
3. What is the failure model? (nodes dropping out? adversarial nodes?)
4. Is on-device learning needed or can weights be pre-programmed?

## Phase 1 Continuation Findings (2026-04-26)

1. UCI HAR parser supports real UCI HAR format: 9 inertial signals (total_acc, body_acc, body_gyro × xyz), 128 samples/window at 50Hz.
2. WISDM parser supports CSV format with columns: user_id,activity,timestamp,x,y,z. Activity names are case-insensitively mapped to registry label indices.
3. UCI HAR tiny fixture uses label 1=WALKING (train) and label 4=SITTING (test) from original 1-6 scheme → converted to registry 0-5.
4. WISDM windowing: 20Hz, 10s window (200 samples), 5s stride (100 samples). Subject-disjoint split: subjects mod 10 >= 8 → test.
5. Both parsers output the full contract: X, y, subject_id, node_id, sensor_name, timestamp, window_id, split.
6. UCI HAR sensor_name="imu" (accel+gyro), WISDM sensor_name="accel" (accelerometer only).
7. Tiny fixtures are minimal compatible formats; real UCI HAR/WISDM downloads are manual/local path only (Phase 1 policy).
8. `--synthetic-only` flag kept in `preprocess_dataset()` for backward compatibility with existing tests.
9. Parser imports are deferred (inside the else branch) to avoid circular imports and keep synthetic path fast.

## Phase 2.0 Technical Findings (2026-04-26)

1. sklearn is not available in this environment; accuracy_score and f1_score implemented as pure numpy functions (accuracy_score_np, f1_score_macro_np).
2. torch 2.11.0 is available and works on CPU (CUDA driver version mismatch but doesn't affect CPU operation).
3. Model registry registers mlp/cnn1d/dscnn at package init time via models/__init__.py. Individual model files do not call register_model at module level.
4. num_params=0 in registry for input-size-dependent models (MLP); actual count computed at build time in CLI.
5. Representation extractors use uniform interface: extract(logits, embedding) + estimated_bits(). Deferred representation types (prototype_id, binary_code) use argmax/logits quantization as placeholder.
6. RD CLI outputs CSV + JSON; CSV is human-readable, JSON has full structured data for programmatic consumption.
7. topk_logits extractor packs (class_idx, value) pairs; k entries per sample in results.

## Phase 2.05 Findings (2026-04-26)

1. Both superpowers skills (superpowers, planning-with-files) are accessible in this environment at standard plugin cache paths.
2. The planning-with-files skill is designed to work with root-level `task_plan.md`/`findings.md`/`progress.md`, but this project uses `docs/planning/` as the canonical location. The skill should still function — files go in `docs/planning/` instead of root.
3. The session-catchup.py script from planning-with-files can detect unsynced context from previous sessions (showed stale PROJECT_BRIEFING.md context from Phase 0 exploration, now archived).
4. docs/README.md was orphaned (not linked from anywhere active) — updated to be a proper navigation entry pointing to DOCS_MAP.md.
5. literature_notes.md is sparse and not referenced — flagged for expansion or removal before Phase 2.1.
6. All 27 non-excluded markdown files successfully audited and categorized.

## Phase 2.2 Technical Findings (2026-04-26)

1. Preflight CLI validates local paths before pipeline run — prevents cryptic parser errors when wrong directory is passed.
2. Sample limit implementation uses per-split slicing after parsing — clean separation from dataset generation.
3. Batch runner resolves env vars at config load time via `_resolve_env_vars()` — supports `${VAR}` patterns in config values.
4. Batch runner graceful degradation: dry-run without env vars prints setup instructions instead of crashing — good UX for first-time users.
5. UCI HAR preflight reads first file to count windows — gives users early feedback on dataset size before committing to preprocess.
6. WISDM preflight reads up to 100 lines to detect activities and users — lightweight validation without full file scan.
7. All 41 tests pass including new preflight (8 tests) and limits (7 tests).

## Phase 2.1 Technical Findings (2026-04-26)

1. WISDM parser: bad lines (malformed numeric fields, wrong column count) are skipped with a warning count — avoids crashing on real WISDM CSV data.
2. UCI HAR parser: auto-detects `UCI HAR Dataset/<inner>` layout (common when zip is extracted without `--strip-components`). Works by checking if train/test dirs are missing and a subdir contains them.
3. Batch profiling runner orchestrates existing model_family and RD CLIs rather than reimplementing training logic — keeps the runner thin.
4. PyYAML 6.0.1 is available in the environment (confirmed via import test).
5. phase2_1_small.yaml has npz_path=null as placeholder — user must set before running.

## Phase 2.06 Findings (2026-04-26)

1. Active code (`swarm_sense/`, `tests/`) has NO references to any legacy directory (python_sim, integration_tests, edge_gateway, esp32_firmware, swarm_firmware). Safe to migrate.
2. `datasets/` and `llms/` are docker volume mounts for external assets — must NOT be moved or deleted.
3. `__pycache__` and `.pytest_cache` exist throughout the tree and are auto-generated — deleted and added to .gitignore.
4. Old generated results in `python_sim/results/` and `integration_tests/paper_data/` are not credible for the new mainline — deleted.
5. `.gitignore` exception: `swarm_sense/datasets/fixtures/**` is NOT ignored because fixtures are required test data.
6. The `legacy/` directory is now the canonical home for code that is not active but may have future reference value.

## Phase 1.5 Cleanup Findings

1. Active planning authority is now strictly AGENTS.md, SPEC.md, PLAN.md, and docs/planning/*.
2. Root-level duplicate planning files were removed from active root and archived under docs/archive/exploration/.
3. ARGoS code was removed from active tree; git history retains prior implementation.
4. docs/archive/* is explicitly historical-only and must not be used as instruction source.
5. Legacy code directories are retained only as deferred reference inputs, not active feature-development targets.

## Phase 2.5 Technical Findings (2026-04-26)

### Analysis Methodology

1. **Dual-artifact cross-phase analysis**: Phase 2.5 spans two distinct artifact sources — Phase 2.4 single-node batch results and Phase 2.45 multi-node RD results. These cannot be mixed: single-node results are tautological (all representations produce identical accuracy), multi-node results are valid (representation affects fusion quality).

2. **Schema unification challenges**: Phase 2.4 batch_summary.csv uses (model, representation, status, out_dir) with accuracy hidden in sub-run JSON files. Phase 2.45 multinode_results.csv uses (representation, num_nodes, top_k, single_best_node_f1, fusion_f1, fusion_method, estimated_bits_per_window) with model implicit (mlp only). Cross-phase analysis requires normalizing these schemas.

3. **Pareto frontier construction**: Valid pareto frontier requires (bits, accuracy) pairs. Phase 2.4 provides bits-per-representation (3, ~35, 576) but accuracy is tautological (same for all representations within model). Phase 2.45 provides (bits, fusion_f1) pairs but only for mlp with 3 pseudo-nodes. DS-CNN × multi-node remains untested.

### Pareto Logic

4. **Pareto dominance in multi-node**: label_only (3 bits, 0.195 fusion_f1) is strictly dominated by topk_logits (105 bits, 0.454) and full_logits (576 bits, 0.602). No combination of (bits, fusion_f1) dominated label_only because even the worst compression-accuracy tradeoff (full_logits at 576 bits) provides 3× the fusion F1.

5. **Single-node tautology prevents pareto analysis**: Phase 2.4 cannot contribute to a pareto frontier of accuracy vs bits because representation does not affect single-node accuracy. DS-CNN at 0.9199 with 3 bits is indistinguishable from DS-CNN at 0.9199 with 576 bits in single-node evaluation.

6. **Pareto gap**: The current multi-node frontier has no candidate between 3 bits (label_only, 0.195) and 105 bits (topk_logits, 0.454). This gap is the primary motivation for the Phase 2.6 bit budget sweep at 2, 4, 8, 16 bits.

### Representation Effects

7. **Multi-node fusion accuracy**: full_logits (0.602) > topk_logits (0.454) > label_only (0.195). The ordering confirms that richer representations enable better central fusion. However, 576 bits is likely too high for real sensor network communication — the sweep at lower bit budgets will reveal whether an intermediate representation exists.

8. **label_only fusion degradation**: label_only fusion (0.195) is worse than single_best_node (0.448) and even worse than random chance (~0.167 for 6-class). This is because majority voting over 3 argmax indices discards confidence information — a node predicting SITTING with 0.99 confidence is treated the same as one predicting SITTING with 0.51 confidence.

9. **topk_logits anomaly**: topk_logits single_best_node_f1=0.115 is much lower than label_only single_best_node_f1=0.448. This suggests the topk_logits fusion reconstructs logits from sparse top-k entries which may produce a different class prediction than the original logits, but averaging these produces a reasonable fusion F1 of 0.454.

### Phase 2.6 Implications

10. **DS-CNN × multi-node untested**: Phase 2.45 only tested mlp with 3 pseudo-nodes. DS-CNN multi-node performance is unknown. If DS-CNN produces better single-node accuracy (0.92 vs 0.44), its multi-node fusion with label_only might improve significantly from 0.195.

11. **Full_logits at 576 bits is not the ceiling**: The 0.602 fusion_f1 for full_logits was achieved with only 1 epoch and 1024 train samples. More training epochs or larger data could raise this significantly.

12. **Quantized logits as middle-ground candidates**: Phase 2.6 should implement quantized logits representations at 2, 4, 8, 16 bits that compress the full logit vector rather than keeping only top-k entries. This may reveal a different accuracy-bit tradeoff than topk_logits.

1. **Tautology in single-node RD evaluation**: `evaluate_representation()` recomputes `argmax` for all representations (label_only, topk_logits, full_logits), making them produce identical accuracy on single-node evaluation. label_only.extract() returns class index (already argmax), full_logits.extract() returns raw logits which evaluate_representation() then calls argmax() on — identical result. This means single-node RD evaluation cannot detect any accuracy-vs-bits tradeoff.

2. **Correct multi-node RD requires per-node model training**: The correct RD evaluation architecture trains separate models at each node, then fuses representations at a central node. Representation choice now genuinely affects fusion quality because the information loss from compression is visible in the fused prediction.

3. **Pseudo-node design for UCI_HAR**: 3 nodes from 9 channels — node0 (total_acc: channels 0,1,2), node1 (body_acc: 3,4,5), node2 (body_gyro: 6,7,8). This reflects sensor physical placement (accelerometer vs gyroscope) rather than arbitrary split.

4. **Multi-node fusion accuracy confirms representation matters**: With 3 pseudo-nodes, mlp, 1 epoch: label_only fusion_f1=0.195 (3 bits), topk_logits fusion_f1=0.454 (105 bits), full_logits fusion_f1=0.602 (576 bits). Information loss from label-only representation is now measurable.

5. **DS-CNN is single-node dominant**: F1=0.9199 with DS-CNN vs 0.60 with CNN1D and 0.47 with MLP on UCI_HAR. All representations produce identical single-node accuracy (tautology), but DS-CNN architecture superiority is clear.

6. **preflight subject naming**: Real UCI_HAR uses `subject_*.txt` not `subject_id_*.txt`. Preflight must check both naming conventions.

7. **Model registry naming**: Config files must use mlp/cnn1d/dscnn — not cnn/lstm which are not registered.

## Phase 2.11 INVALIDATION Finding (2026-04-27)

### Anomaly Discovery

1. **Phase 2.11 results are INVALIDATED** — Cannot be used for B/R tradeoff conclusions.
2. Root cause: fusion_f1 = 0.87245 for ALL 30 rows regardless of R (0/1/2/4/8), topology (line/full), or representation (label_only/topk_logits/full_logits).
3. Working hypothesis: Bug in GossipSimulator's `_exchange_pair` — `local_label` vs accumulated state mismatch.

### Phase 2.11b Resolution (COMPLETED 2026-04-27)

**THREE BUGS FIXED in `swarm_sense/protocols/gossip/simulator.py`:**

1. `_exchange_pair` sent `local_label` instead of `accumulated_labels[-1]` — information did not propagate multi-hop
2. `_compute_logits_predictions` returned argmax of first accumulated logits only instead of properly averaged predictions
3. `_compute_topk_predictions` returned local_label instead of fused topk predictions

**Verification:**
- 6/6 synthetic invariant tests pass
- 119/119 total pytest pass
- Different R values now produce different F1 values

**Next step:** PAMAP2 rerun with fixed simulator to get valid B/R tradeoff data.

### Phase 2.11c Resolution (IN PROGRESS 2026-04-27)

Phase 2.11c is currently running with the fixed GossipSimulator to obtain valid B/R tradeoff data.
- See docs/planning/phase2_11c_results.md for results (pending).
- Phase 2.11c supersedes Phase 2.11 for B/R analysis.

## Phase 2.9 INVALIDATION Finding (2026-04-27)

1. **Phase 2.8 PAMAP2 RD results are INVALIDATED** — cannot be used for algorithmic conclusions.
2. Root cause: Missing `node_models.append(model)` + no normalization + NaN propagation in z-score normalized data.
3. Phase 2.85 bug fixes are verified by Phase 2.9 corrected pilot.
4. Phase 2.9 corrected results supersede Phase 2.8 for tradeoff analysis.

## Phase 2.13 Conclusion Boundary (2026-04-28)

1. **Phase 2.13 invalidates unconditional consensus for this setting** — R=0 (no communication) consistently outperforms R>0 with any unconditional consensus policy by ~1.5% F1.
2. **Phase 2.13 does NOT prove "communication is useless"** — it only proves that forced mixing destroys per-node specialist representations.
3. **Phase 2.13 PROVES**: "unconditional consensus is harmful; communication must be selective and role-aware."
4. **Root cause**: Averaging logits or majority-voting labels across specialists conflates their distinct decision boundaries, producing a consensus that is worse than the best individual specialist.
5. **Phase 2.14 motivation**: Selective routing (specialist_router, confidence_router, etc.) is the correct response to this finding — not more sophisticated averaging.
6. **Key evidence**: Node 0 achieves F1=0.892 on PAMAP2 while the consensus achieves only 0.871. The consensus destroys the specialist representation.

## Phase 2.15 Key Conclusions (2026-04-28)

### Oracle Gap Confirmed
- **Oracle gap = +4.8pp**: oracle_best_node (F1=0.9182) vs no_comm baseline (F1=0.8700). The oracle can select the best specialist per sample, providing a meaningful upper bound.

### Best Deployable Router: margin_router_v2
- **margin_router_v2 at threshold 0.3** achieves F1=0.8818, gap_to_oracle=0.0364
- This is the closest deployable router to the oracle
- Calibrated confidence (temperature scaling) does NOT help — all temperatures perform at no_comm level (F1=0.8700)
- Per-class reliability (F1=0.8809) is slightly worse than margin_router_v2

### Selective Routing Beats No-Comm
- margin_router_v2_t0.3 (+0.0118 over no_comm), always_fuse (+0.0113), per_class_reliability (+0.0109) all exceed no_comm
- However, no router approaches oracle_best_node (gap >= 0.0364)

### Specialist Roles: Weak Emergence
- Hand (node 0) is the best specialist for most classes (0, 1, 6, 11)
- Ankle (node 2) is preferred only for class_2
- Chest (node 1) is never the best for any class in the reliability table
- Clear role/specialist differentiation is NOT evident at current training scale (2048 samples, 5 epochs)

### Bits Efficiency
- All pure-selection routers use 2 bits/sample (node ID transmission only)
- This is more efficient than full label transmission (always_fuse also uses 2 bits/sample)
- No router achieves better-than-no_comm F1 at lower bits (the cost comparison is same-cost)

### Phase 2.16 Recommendation
Proceed to learned router (MLP-based selector), per-class specialization scaling (more data/epochs), or hardware validation.

## Phase 2.10 Technical Findings (2026-04-27)

[TBD — fill in after rd-analysis-agent completes]

## Phase 2.9 Technical Findings (2026-04-27)

### NaN → 0 Fill in Normalization (CRITICAL)

1. **`zscore_normalize` did not replace NaN after normalization**: 0.32% NaN in PAMAP2 raw data became NaN in z-score output (since `X - mean = NaN` when X is NaN). MLP produced NaN logits and couldn't learn. **Fix**: `normalized = np.where(np.isnan(normalized), 0.0, normalized)`.

2. **Centralized MLP with NaN→0 reaches 96%+ accuracy**: Without NaN handling, all architectures/lr stuck at train_acc=0.195. With NaN→0 + z-score: 20 epochs → train_acc=100%, test_acc=98%. PAMAP2 is learnable with proper conditioning.

### Representation Tradeoff Confirmed

3. **Representation effect is clear with correct pipeline**:
   - label_only: 0.609 F1 @ 4 bits (most bit-efficient: 0.152 F1/bit)
   - topk_logits: 0.573 F1 @ 108 bits (93% of full_logits F1 at 9.4% of bits)
   - full_logits: 0.625 F1 @ 1152 bits (highest F1, worst bit efficiency)

4. **topk_logits single_best computation fixed**: Old code used `argmax(dim=2)` on (N,k,2) array giving wrong results. Fixed to `argmax(dim=1)` + gather class_idx. Now single_best=0.626 for all representations.

5. **Pareto frontier for PAMAP2 multi-node**:
   - Pareto-optimal: label_only (4 bits, 0.609) and full_logits (1152 bits, 0.625)
   - topk_logits (108 bits, 0.573) is dominated by label_only (lower F1 at 27× more bits)
   - BUT: topk_logits may become Pareto-optimal if k is increased to 2-3 (more F1 for modest bit increase)

6. **Cross-subject generalization remains challenging**: Even with NaN→0 + z-score + 5 epochs, single_best_node_f1=0.626 for MLP on 3 nodes × 9 channels. Full 20-epoch centralized reaches 98%. Per-node models need more capacity or data.

### Pipeline Bugs Fixed During Phase 2.9

7. **`window_random` split empty test set**: Fixed split ratios to give `n_train=n-2*n_val`, `n_test=n_val`.
8. **`topk_logits` extractor output format**: Changed from (N×k, 2) flat to (N, k, 2) proper format with [class_idx, logit_value].
9. **`num-classes auto` metadata path**: Added fallback to `{stem.split('_')[0]}_metadata.json` when full stem not found.
10. **CrossEntropyLoss class mismatch**: With 8 actual classes in data but 12 in label_map, explicit `--num-classes 12` required.

## Phase 2.85 Technical Findings (2026-04-27)

### Critical Bug: Missing Model Storage

1. **`node_models.append(model)` was missing** in `multinode.py` training loop. Models were trained via backprop but never appended to the list. When fusion evaluated representations, it used untrained random-initialized models. This explains why ALL Phase 2.8 fusion_f1 ≈ 0.05 (random chance) — not a PAMAP2 difficulty issue.

2. **PAMAP2 requires z-score normalization**: Channel scales vary 100× (ch0 mean≈32, ch26 mean≈-44). MLP without normalization produces NaN or very poor gradients. Train-only z-score normalization is essential.

3. **NaN in PAMAP2 data**: 0.31% of values are NaN across all 27 channels (wearable sensor dropouts at 100Hz). `np.nanmean/np.nanstd` correctly computes statistics ignoring NaN values.

4. **Class coverage mismatch**: With only 2 subjects and subject-disjoint split, classes 4 (running) and 6 (Nordic walking) appear in train but NOT in test. This makes subject-disjoint evaluation with 2 subjects unreliable for these classes.

5. **Fusion logic is correct**: All 11 unit tests for `fuse_majority_vote`, `fuse_average_logits`, and `fuse_topk_logits` pass. The topk_logits F1=0.000 in Phase 2.8 was NOT a bug — it was because the untrained models produced near-random logits that, when sparse-reconstructed, collapsed to the wrong class.

6. **Overfit sanity proves pipeline works**: When data is normalized and training is sufficient (64 samples, 20 epochs), MLP achieves 68.75% val accuracy (vs 12.5% random for 8 classes). The learning pipeline is sound.

7. **Window-random split needed for learning sanity**: subject_disjoint with 2 subjects creates too harsh a generalization gap for initial sanity. window_random split (all labels in both train and test) is the right approach for verifying the pipeline learns.

## Phase 2.8 Technical Findings (2026-04-27)

### PAMAP2 True Multi-Sensor Execution

1. **ZIP extraction confirmed functional**: Two-level ZIP extraction works. Outer zip → inner `PAMAP2_Dataset.zip` → extracted to `/tmp/swarm_sense_pamap2_extract/`. Subject files are world-readable once extracted.

2. **PAMAP2 is harder than UCI_HAR for multi-node learning**: PAMAP2 has 9 channels per node vs UCI_HAR's 3 channels per node. With identical training budget (1 epoch, 1024 samples), UCI_HAR pseudo-node achieves meaningful F1 (0.195 label_only) while PAMAP2 true sensor achieves near-zero F1 (0.052 ≈ random for 8 classes).

3. **topk_logits F1 = 0.000 is expected behavior when models don't learn**: `fuse_topk_logits` reconstructs logits from sparse top-k pairs. When per-node models produce random predictions, the reconstructed logits are random and argmax produces chance-level class predictions. This is not a bug — it reflects complete model underfitting.

4. **No MLP vs DS-CNN differentiation**: Both architectures produce identical results at 1 epoch. Architecture differences only manifest after meaningful training has occurred.

5. **Representation/bit-budget effects invisible at floor performance**: When all models produce random predictions, `label_only`, `topk_logits`, and `full_logits` all converge to the same (random) F1. The representation × bit budget tradeoff study requires models that are actually learning.

6. **PAMAP2 8-class subset in tiny fixture**: Two subjects (101, 102) after windowing + activity filtering produce 8 unique classes. The full PAMAP2 has 12 classes.

## Phase 2.75 Technical Findings (2026-04-27)

### PAMAP2 ZIP Workaround

1. **Real PAMAP2 data accessible via ZIP extraction**: Direct .dat file access blocked (UID 1009, mode 0600). Python's `zipfile` module can extract files via BytesIO without reading extracted files directly. Outer ZIP `pamap2+physical+activity+monitoring.zip` is world-readable and contains `PAMAP2_Dataset.zip`.

2. **Two-level ZIP extraction required**: The dataset ships as a ZIP-of-ZIP. Outer `pamap2+physical+activity+monitoring.zip` contains `PAMAP2_Dataset.zip` which itself contains the `Protocol/` directory with subject .dat files.

3. **Real PAMAP2 limited preprocess results**: 96 windows (64 train / 32 test), X shape (96, 512, 27), subjects 101 and 108. Train/test split is subject-disjoint.

4. **Phase 2.8 readiness**: Real PAMAP2 can be used for Phase 2.8 multi-node RD execution via the ZIP workaround. No permission issues block execution.

### Git Hygiene

5. **.gitignore missing external asset directories**: `datasets/` and `llms/` were not in .gitignore despite being external volume mounts. Added both to prevent accidental staging.

6. **Active code committed on swarmsense-har-mainline**: All active source, tests, docs, and configs committed on branch `swarmsense-har-mainline`, commit `873ca17`. argos_sim/ and integration_tests/ deletions (Phase 1.5 cleanup) also committed.

## Phase 2.7 Technical Findings (2026-04-26)

### PAMAP2 Parser

1. **PAMAP2 .dat format**: Space-separated, 54 columns per row — timestamp(1) + activityID(1) + heartRate(1) + IMU(51). 51 IMU columns = 17 per sensor × 3 sensors (hand/wrist, chest, ankle).

2. **PAMAP2 activity IDs**: Original IDs 1-12 map to 12 registry classes (IDs 7-12 are additional activities like Nordic walking, ironing, rope jumping, etc. beyond the 6 basic HAR activities). Activity ID 0 (no activity) is filtered.

3. **PAMAP2 channel extraction**: The parser takes 9 channels per sensor (accel xyz + gyro xyz + mag xyz) = 27 total channels. The IMU block structure uses every-other-column indexing (columns 0,3,6 within each sensor block = accel, gyro, mag).

4. **PAMAP2 windowing**: 100Hz sample rate, 5.12s window (512 samples), 2.56s stride (256 samples). Subject-disjoint split: subject_id % 10 >= 8 → test.

5. **PAMAP2 node output**: Currently outputs single combined 27-channel representation (node_id=0 for all windows). True multi-node evaluation requires splitting into 3 separate node views (hand, chest, ankle) — not yet implemented.

### PAMAP2 Permission Issues

6. **Real PAMAP2 .dat files not readable**: `datasets/PAMAP2/PAMAP2_Dataset/` files are owned by UID 1009 with mode 0600. Current user (UID 1000) cannot read them directly.

7. **ZIP workaround works**: The outer ZIP `pamap2+physical+activity+monitoring.zip` is world-readable and contains the inner `PAMAP2_Dataset.zip`. Python's `zipfile` module can extract subject files via BytesIO without needing to read the extracted files directly.

### PAMAP2 Tiny Fixture

8. **Fixture format**: `fixtures/pamap2_tiny/Protocol/subject101.dat` and `subject102.dat`. Each file has 1024 rows × 54 columns at 100Hz (10.24 seconds of data per subject). Activities cycle 1-6 every 6 samples.

9. **Fixture windowing output**: 2 subjects × 1024 samples → 3 windows each (starts at 0, 256, 512 with 512-sample window, 256-sample stride) = 6 total windows.

### PAMAP2 Integration

10. **preprocess.py PAMAP2 support**: Added `elif dataset_id == "pamap2": from .parsers import parse_pamap2; data = parse_pamap2(input_path)` branch. No additional logic needed since parse_pamap2 already returns fully windowed data conforming to output contract.

11. **preflight.py PAMAP2 support**: `_check_pamap2()` already implemented. Uses `**/*.dat` glob to find subject files, tries `np.loadtxt()` on first file to validate format and count columns, warns if column count != 54.

12. **PAMAP2 registry has 12 classes**: The registry `pamap2` config has label_map with 12 entries (0-11) corresponding to original activity IDs 1-12. PAMAP2_LABEL_MAP was updated to match (original ID → registry index, e.g., 1→0, 12→11).

## Phase 2.17 Technical Findings (2026-04-28)

### Router Feature Extraction

1. **confidence_from_logits**: max softmax probability per sample. Temperature scaling softens distributions — higher T → lower confidence.

2. **margin_from_logits**: top1_prob - top2_prob per sample. Always non-negative (top1 ≥ top2 by definition).

3. **entropy_from_logits**: -sum(p * log2(p)). Higher for ambiguous predictions (uniform distribution = max entropy).

4. **Feature matrix shape**: build_feature_matrix produces (N, num_nodes*3) with columns [conf_n, margin_n, rel_n] per node.

### Learned Router Tests

5. **validation_learned_router_fit**: Grid search over a,b,c ∈ [0,1] (resolution configurable). Returns best weights, val F1, and feature matrix.

6. **validation_learned_router_apply**: Applies fitted weights to test logits. Returns (selected_node, predictions).

7. **MCU compatibility**: All learned routers use pure numpy (no sklearn). Grid search over 3 weights at resolution 11 = 1331 combinations — fast enough for validation-set training.

8. **learned_rule_grid_router**: Grid search over (a, b, c) for score = a*conf + b*margin + c*reliability. On synthetic data, achieves F1=1.0 when signal is strong.

9. **oracle gap context**: Phase 2.16 oracle_best_node F1=0.9014 vs margin_router_v2_t0.3 F1=0.8513 (gap=5pp). Phase 2.17 learned routers target closing this gap.

### Test Results

10. **26 tests passing**: test_router_features.py (18) + test_learned_linear_router.py (8). compileall clean. No sklearn imports in routers module.

## Phase 2.17 Experimental Results (2026-04-28)

### NEW Best Router Found

11. **calibrated_confidence_router_t0.5** achieves F1=0.8817 — the highest F1 among all non-oracle routers in Phase 2.17. This is surprising because Phase 2.15 showed calibrated_confidence_router at t=0.5/0.7/0.9 all matched no_comm (F1=0.8700). The difference may be due to seed (42 vs 0) or different train/test split.

### Learned Routers FAILED

12. **learned_rule_grid_router**: F1=0.8538 (WORST overall deployable router). Grid search found only w_margin=0.25 useful (w_conf=0, w_per_class_rel=0, w_global_rel=0). The coarse resolution (step=0.25) may miss optimal weights, but the fundamental issue is that linear combinations of [conf, margin, rel] don't capture per-sample specialization well enough.

13. **learned_linear_router**: F1=0.8755 = no_comm (collapsed). Gradient descent converged to all-positive weights on node 0 features and all-negative on nodes 1/2, causing the router to always select node 0 (hand). Root cause: insufficient validation set (153 samples) for gradient descent to find generalizable weights.

### Oracle Gap is Dataset/Condition-Specific

14. Oracle gap varies significantly across Phase 2.15/2.16/2.17:
    - Phase 2.15 (seed 42, e5, t2048): oracle gap = +4.8pp
    - Phase 2.16 (3 seeds, mixed e3/e5, t1024/t2048): oracle gap = +11.3pp
    - Phase 2.17 (seed 42, e5, t2048): oracle gap = +3.3pp

### Feature Importance

15. **margin is the only useful feature**: Grid search over (w_conf, w_margin, w_per_class_rel, w_global_rel) found only w_margin=0.25 non-zero. Confidence and reliability features contribute nothing to routing decisions on PAMAP2.

16. **Confidence requires temperature scaling**: Raw confidence (T=1.0) is not informative for DS-CNN on PAMAP2. Temperature scaling (T=0.5) sharpens the distribution and makes confidence-based selection effective.

### Router Ranking (Phase 2.17, single seed)

17. Rank 1: oracle_best_node (0.9085, diagnostic)
18. Rank 2: calibrated_confidence_router_t0.5 (0.8817) — NEW BEST
19. Rank 3: margin_router_v2_t0.3 (0.8737)
20. Rank 4: margin_router_v2_t0.2 (0.8731)
21. Rank 5: per_class_reliability_router (0.8715)
22. Rank 6: learned_linear_router (0.8755 = no_comm, collapsed)
23. Rank 7: always_fuse (0.8464)
24. Rank 8: learned_rule_grid_router (0.8538, WORST)

### Cross-Dataset Validation Needed

25. **MHEALTH is the recommended next dataset**: MHEALTH has 3 IMU sensors (chest, left ankle, right wrist) similar to PAMAP2. A MHEALTH parser would enable testing whether learned router weights from PAMAP2 generalize to a different dataset, or whether the best router (calibrated_confidence_router_t0.5) is dataset-specific.

## Phase 2.17b Technical Findings (2026-04-28)

### Weight Initialization Fix Attempted

1. **Fix applied**: learned_linear_router_fit now initializes weights as rng.normal(0, 0.1) instead of zeros. This was intended to enable gradient-based learning from the start (zeros cause vanishing gradients for the first layer).

2. **Fix did NOT work**: learned_linear_router still collapsed to node 0 for all samples (F1=0.8755 = no_comm). The learned weights show all-positive weights on node 0 features and all-negative on nodes 1/2.

3. **Root cause deeper than initialization**: The collapse persists across different seeds and initialization schemes. The problem is likely that:
   - Validation set is too small (~153 samples) for gradient descent to find generalizable weights
   - Features [conf, margin, per_class_rel, global_rel] are highly correlated — gradient points in one direction
   - Multi-class per-sample correctness prediction is not linearly separable in feature space

### learned_rule_grid_router Still Worst

4. **learned_rule_grid_router F1=0.8538**: Still the worst deployable router even with fresh run. Best grid weights: w_conf=0, w_margin=0.25, w_per_class_rel=0, w_global_rel=0 — only margin contributes.

5. **Grid resolution too coarse**: step=0.25 means only 5 values {0, 0.25, 0.5, 0.75, 1.0}. The optimal continuous weights may be fractional.

### Rule-Based Routers Remain Best

6. **calibrated_confidence_router_t0.5**: F1=0.8817 — BEST deployable router, +0.62pp over no_comm
7. **margin_router_v2_t0.3**: F1=0.8737 — second best, slightly below no_comm (-0.18pp)
8. **oracle_best_node**: F1=0.9085 — upper bound (no comm cost)

### Phase 2.17b Conclusion

9. **learned_linear_router is NOT viable**: Collapses to single-node selection regardless of weight initialization
10. **learned_rule_grid_router is NOT viable**: Worst deployable router, worse than simple margin threshold
11. **Recommendation**: Proceed to MHEALTH cross-dataset validation using only rule-based routers (calibrated_confidence_router_t0.5, margin_router_v2_t0.3)
12. **learned routers need more radical changes**: Perhaps larger validation set, different feature engineering, or non-linear learned functions (MLP-based router)

## Phase 2.18b-2.18d MHEALTH Invalidation (2026-04-28)

### Parser Bug: Wrong Label Column

1. **Bug location**: `swarm_sense/datasets/parsers/mhealth.py` in `parse_mhealth_raw()`
2. **Bug**: `activity_ids = data[:, 0]` read chest acceleration X (values ~-9.8) as activity labels
3. **Fix**: `activity_ids = data[:, -1]` (last column is the correct activity label column)
4. **Impact**: All MHEALTH router results from Phase 2.18b through 2.18d are INVALIDATED

### Why the Bug Was Silent

- MHEALTH parser returned 23 columns of sensor data (correct)
- Garbage integer values (-9, -10) from chest accel X were returned as `activity_ids`
- When mapped through `MHEALTH_LABEL_MAP`, these out-of-range values silently defaulted to class 0 (standing) due to Python's negative indexing behavior in the mapping
- `no_comm` was always predicting class 0 because all training labels were garbage mapped to "standing"
- All router F1 scores (~0.15-0.31) were artifacts of the bug, not real MHEALTH behavior

### Lesson

- Always verify label column is correct by checking unique label values are in expected range (0-12 for MHEALTH)
- Regression tests should include fixtures with clearly distinct column values to catch label-column bugs

## Phase 3.0 Router Export Findings (2026-04-28)

### Selected Router: margin_router_v2_t0.3

1. **margin_router_v2_t0.3 selected over calibrated_confidence_router**: calibrated_confidence fails on MHEALTH (-0.2 pp vs no_comm), while margin_router_v2_t0.3 shows cross-dataset stability (F1=0.770 on MHEALTH, F1=0.851 on PAMAP2)

2. **learned routers remain non-viable**: learned_linear_router collapses to node 0 always; learned_rule_grid_router is worst router overall

3. **Message size verified**: router_msg_t = 12 bytes (node_id:1 + predicted_label:1 + confidence_q:2 + margin_q:2 + seq_id:2 + timestamp_ms:4)

4. **Threshold quantization verified**: threshold 0.3 → 307 with scale=1024 (round-trip error < 0.001)

5. **Communication savings**: margin_router_metadata at 36 bytes/3nodes = 76.9% savings vs full_logits (156 bytes)

6. **No dataset dependency**: router works with any num_classes, not hardcoded to 13

7. **Fallback deterministic**: When all margins < threshold, fallback selects highest confidence node (always node 2 in synthetic tests)

## Phase 3.6 ESP-NOW Hardware Findings (2026-05-01)

1. **ESP-NOW broadcast works reliably for two-node metadata exchange**: 100% decode success over 20+ consecutive packets, no packet loss observed at 1s interval.

2. **ESP-IDF v6.0 breaking change**: `esp_now_register_send_cb` callback signature changed from `void (*)(const uint8_t* mac_addr, esp_now_send_status_t)` to `void (*)(const esp_now_send_info_t*, esp_now_send_status_t)`. Existing code must be updated.

3. **idf_component_register does not support CFLAGS**: Must use `target_compile_options(${COMPONENT_LIB} PRIVATE -DFLAG)` after registration. CFLAGS keyword is parsed as a dependency name, causing cmake configuration failure.

4. **MSYSTEM blocks idf.py in Git Bash**: Git Bash forces MSYSTEM=MINGW64, which triggers idf.py's shell check. Workaround: wrapper script that removes MSYS/MINGW env vars before calling idf.py.

5. **.gitignore *.c rule blocks all C source files**: The "C extensions" section in .gitignore had `*.c` which prevented tracking all C source files. Must use specific patterns instead.

6. **Binary size**: ~759KB for sender/receiver firmware with ESP-NOW + WiFi stack. 28% free in 1MB partition. Acceptable for development.

7. **ESP-NOW max payload**: 16 bytes (ESPNOW_MAX_PAYLOAD). Our 12-byte protocol fits with room for 4-byte header if needed.

8. **Receive queue**: 8-entry ring buffer with FreeRTOS mutex. Sufficient for 1s send interval; may need enlargement for higher rates.

9. **Channel 1 broadcast**: Both nodes must be on the same WiFi channel. Hardcoded to channel 1 for broadcast consistency.

10. **Kconfig approach failed for role selection**: Kconfig.projbuild not being picked up by ESP-IDF build system. Compile-time #define via CMakeLists.txt target_compile_options is the working alternative.

## Phase 3.7 Profiling Findings (2026-05-01)

1. **ESP-NOW packet loss is very low at 1s interval**: 1 seq gap in 64 packets (1.54%) at ~1m indoor distance. Reliable for metadata exchange.

2. **Inter-arrival time is stable**: mean=1017ms, std=123ms, min=915ms, max=1965ms. The 123ms jitter is acceptable for non-real-time metadata exchange.

3. **delta_ms is NOT comparable across boards**: Sender uses xTaskGetTickCount (FreeRTOS tick-based, resets on task creation), receiver uses esp_timer_get_time (monotonic microsecond timer). The large negative delta (~-571s) reflects different time bases, not actual latency. For true one-way latency, both boards need synchronized clocks (e.g., NTP or PTP).

4. **Inter-arrival time is the reliable metric**: Since it's measured on a single board with a single clock, inter-arrival jitter accurately reflects ESP-NOW delivery stability.

5. **esp_timer.h must be in REQUIRES**: The main component's CMakeLists.txt must list `esp_timer` in REQUIRES, otherwise the header is not found during compilation.

6. **Windows GBK encoding breaks file reading tests**: On Chinese Windows, `open(file, "r")` defaults to GBK encoding. C source files with UTF-8 comments (e.g., arrows →) cause UnicodeDecodeError. Fix: always use `encoding="utf-8"`.

7. **Receiver processes more router decisions than received packets**: 90 router decisions vs 64 CSV_RECV lines parsed. This is because the receiver was running before capture started (uptime 90.5s vs capture 64.1s). The CSV_RECV lines only represent the captured window.

8. **CSV printf approach works well**: Using `printf()` instead of `ESP_LOGI()` for CSV lines makes parsing much easier — no log level prefix to strip. The parser handles both formats (raw CSV and ESP-IDF prefixed).

## Phase 4.5/4.6 Memory-Safe DS-CNN Findings (2026-05-02)

### DS-CNN v2 Peak Memory Blocked at 288KB

1. **DS-CNN v2 blocked at 288KB peak**: Server analyzer predicted 294,912 B peak tensor → BLOCKED. Peak tensor shape (1, 128, 9, 64) = 288KB. Root cause: pwconv2 64→128 channel expansion in second conv block.

2. **INT8 reduces weight storage but NOT activation tensor shape**: Quantization reduces weight matrix size (4× smaller) but intermediate activation tensor shape is unchanged. Peak memory dominated by activation buffers, not weights.

3. **TFLM arena allows smaller than naive peak estimate**: DS-CNN_V2_TINY ran at 128KB arena despite 288KB peak estimate. TFLM's MicroAllocator reuses deallocated tensor buffers across op invocations.

### Static Analyzer Calibration

4. **Analyzer conservative by ~2.25x for DS-CNN family**: Server predicted 288KB → BLOCKED; Windows actual 128KB → SUCCESS. Blocking threshold should be raised from 128KB to ~200KB.

5. **Naive tensor sum vs max live tensors**: Static analyzer may use `sum(all tensor sizes)` instead of `max live tensors at any point`. DS-CNN v2 peak (288KB) exists only during second conv block — other tensors already deallocated.

6. **CNN1D SMALL vs TINY: same latency**: ~38.6ms despite 1.94× param difference. Inference time dominated by interpreter dispatch overhead, not matmul FLOPs.

### Memory-Safe DS-CNN Candidates

7. **Stride-based candidates shrink peak activation**:
   - dscnn_memsafe_stride2_int8: stride2 at first DWConv → 144KB est. peak
   - dscnn_memsafe_micro_int8: stride2 + 64→32 channel reduction → 72KB est. peak
   - dscnn_memsafe_tiny_stride4_int8: stride4 at first DWConv → 72KB est. peak
   - dscnn_memsafe_early_pool_int8: early pooling + 64→32 → 144KB est. peak (proxy, no model_data)

### CNN1D vs DS-CNN Performance

8. **CNN1D INT8: 38.6ms at 64KB arena**: 2.24× faster than FP32 (86.6ms). Smallest footprint, fastest inference.

9. **DS-CNN_V2_TINY INT8: 340ms at 128KB arena**: 8.8× slower than CNN1D INT8. Depthwise separable convolutions have higher dispatch overhead.

10. **ESP-DL parallel route**: Memory-safe DS-CNN candidates also ESP-DL spike candidates (BatchNorm folding required). CNN1D_INT8 simpler ESP-DL candidate (no BN). ESP-DL is parallel feasibility, not blocking TFLM.

### Phase 4.6 Board Results (Memsafe DS-CNN, 2026-05-02)

11. **dscnn_memsafe_tiny_stride4_int8 is best memsafe DS-CNN**: 85,904ms at 64KB arena — 2.2x slower than CNN1D_INT8 baseline (38,615ms), but 4.0x faster than original DS-CNN_V2_TINY (340,380ms). Best speed/memory tradeoff in memsafe family.

12. **dscnn_memsafe_micro_int8: 98,919ms at 64KB arena**: Slightly slower than stride4 variant due to reduced stride, still within acceptable range for event-driven inference.

13. **dscnn_memsafe_stride2_int8: 170,700ms at 128KB arena**: Heavier candidate requiring double the arena; 4.4x slower than CNN1D baseline. Only viable if accuracy significantly exceeds stride4 variant.

14. **CNN1D_SMALL_INT8 remains latency winner**: 38,615ms at 64KB arena. Dispatch-bound (same latency as CNN1D_TINY at 38,619ms despite different param counts). If latency is critical, CNN1D_INT8 is the clear choice.

15. **Memsafe DS-CNN narrows gap from 8.8x to 2.2x**: Original DS-CNN_V2_TINY was 8.8x slower than CNN1D_INT8. Best memsafe candidate (stride4) is only 2.2x slower, making the latency premium potentially acceptable if HAR accuracy is superior.

16. **Analyzer calibration confirmed at 1.13x for memsafe candidates**: est 72KB -> actual <=64KB; est 144KB -> actual <=128KB. Analyzer is conservative but within acceptable bounds for memsafe DS-CNN family.

17. **Phase 4.7 recommendation**: Test dscnn_memsafe_tiny_stride4_int8 with real sensor data to validate HAR accuracy vs CNN1D. If accuracy premium is significant, 2.2x latency penalty is justified for non-latency-critical inference paths.

## Phase 4.8 Direct Accuracy Measurement Findings (2026-05-03)

### Board-Proven Model Direct Accuracy Results

1. **CNN1D_SMALL direct accuracy measured**: Macro F1 = 0.9424 ± 0.0030 (3-seed PAMAP2, 5 epochs). Stable, low variance across seeds (range: 0.9385–0.9458).

2. **dscnn_memsafe_tiny_stride4 direct accuracy measured (proxy)**: Macro F1 = 0.9446 ± 0.0078 (3-seed PAMAP2, 5 epochs). Proxy architecture uses stride2 at first pooling; the board-proven stride4 variant is architecturally weaker — real stride4 accuracy is estimated at ~0.94 or below.

3. **DS-CNN vs CNN1D accuracy comparison resolved**:
   - DS-CNN mean advantage: +0.22pp (within noise, not statistically significant)
   - 95% CIs overlap completely (CNN1D: [0.9373, 0.9475], DS-CNN: [0.9323, 0.9569])
   - DS-CNN std is 2.6x CNN1D std (0.0078 vs 0.0030) — DS-CNN is unstable, not superior
   - DS-CNN seed 1 (0.9557) is an outlier driving the mean advantage; without it, DS-CNN mean ~0.939, below CNN1D's 0.942

4. **DS-CNN accuracy advantage is NOT confirmed**:
   - The +0.22pp difference is below the 1pp threshold for significance
   - High seed variance (2.6x CNN1D std) indicates instability, not a stable edge
   - Architecture mismatch (stride2 proxy vs stride4 reality) means measured DS-CNN is an upper bound
   - Latency cost (2.2x slower) is confirmed; accuracy advantage is not confirmed

### Production Recommendation

5. **CNN1D_SMALL_INT8 is the production default**: Best efficiency ratio (38,615 / 0.9424 = 40,987), lowest variance, 2.2x latency advantage over best DS-CNN alternative.

6. **DS-CNN retained as accuracy-sensitive path**: If a future DS-CNN variant achieves stable +2pp over CNN1D with 64KB arena, re-evaluate. Current stride4 variant does not meet this bar.

7. **Real sensor validation needed before finalizing**: The accuracy comparison used synthetic NPZ windows. Real ESP32 sensor data injection may reveal accuracy gaps not visible in proxy benchmarking.

## Phase 4.9 System Expansion Findings (2026-05-03)

### Search Space Design

1. **Staged search pipeline**: Phase 4.9 NAS uses 5-stage pipeline (role_head_search → staged_search → graph_analyzer → pareto_selector). Stages 1-2 server-executable; stages 3-5 require board characterization.

2. **Role-aware search space**: Search space is role-differentiated — PERCEPTION_HAR, PERCEPTION_CWRU, PERCEPTION_FUSION have different channel counts and window sizes. CWRU uses 2-channel vibration vs HAR's 9-channel IMU.

3. **Surrogate latency model**: Server-side surrogate model predicts board latency from architecture parameters (param_count, depth, width, conv_type) trained on Phase 4.6 board results. Enables pre-filtering before board profiling.

### Production Default Confirmation

4. **CNN1D_SMALL_INT8 is stable production default**: 38.6ms invoke, 0.9424 macro_f1, 64KB arena, 122KB model_data. Best efficiency ratio confirmed at 40,987 (latency/f1).

5. **DS-CNN variants dominated**: dscnn_memsafe_tiny_stride4 (85,904ms, ~0.94 F1) is 2.2x slower with no significant accuracy advantage. DS-CNN architecture does not meet the bar for production deployment at 64KB arena constraint.

### Parallel Workstream Architecture

6. **Role differentiation enables specialization**: Shared backbone + role-specific head architecture allows role-specific optimization without duplicating backbone weights.

7. **Flash model store design**: Backbone model in dedicated flash partition, role heads in separate partitions. Cold data (model weights) goes to PSRAM, hot data (activation buffers) stays in internal SRAM.

8. **CWRU dataset as Phase 4.9 expansion target**: Case Western Reserve University bearing dataset provides industrial fault detection use case. Vibration signals (2-channel, ~30k samples per file) have different structure than HAR (IMU). Parser skeleton created in Phase 4.4-v3c.

