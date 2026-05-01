# Server Reentry Dirty Reference Audit

Date: 2026-04-30
Reference path: /home/appuser/projects/swarm_research (dirty/source repo)
Target path: /home/appuser/AutoRole

## 1. Does dirty/source contain anything AutoRole needs for Phase 4.0?

**No.** The dirty/source repo does not contain any Phase 4.0-specific artifacts.

Key findings:
- `swarm_sense/export/model/generate_c_array.py` — **IDENTICAL** to AutoRole version. No delta.
- `swarm_sense/export/model/export_dscnn_torchscript.py` — **IDENTICAL** to AutoRole version. No delta.
- `swarm_sense/export/router/export_margin_router.py` — present in AutoRole, not in dirty source (AutoRole has the more complete implementation).
- `firmware/esp32s3_swarmsense/` in dirty source — structurally similar but older; AutoRole's version has the Phase 3.7/3.8/3.9 updates (ESP-NOW reliability profiling, simplified LED palette, multi-rate profiling scripts).
- No `weights/` directory in dirty source's `swarm_sense/export/model/` — the dirty source has never successfully exported a real model.

The dirty source is a lagging snapshot of AutoRole's Phase 3.3-3.4 state. All Phase 4.0-relevant code (model generation scripts, C array export, profiler firmware skeleton) does not exist in dirty source.

## 2. Any TFLM/ESP-NN integration plans in dirty source?

**No.** No TFLM/ESP-NN integration plans exist in the dirty source that are not already in AutoRole.

- The dirty source has no `swarmsense_model` component with real TFLM inference — only the stub (`swarmsense_model_stub.c` which returns synthetic results).
- The dirty source has no model profiler firmware (Phase 4.0's target output).
- AutoRole's `firmware/esp32s3_swarmsense/components/swarmsense_model/swarmsense_model_stub.c` and the dirty source's stub are functionally identical (both synthetic).

## 3. Any model export code in dirty source not in AutoRole?

**No.** All model export code in dirty source is already present in AutoRole, and AutoRole's versions are identical or newer.

Specifically:
- `generate_c_array.py` — identical
- `export_dscnn_torchscript.py` — identical
- No TFLite conversion code exists in either repo (TensorFlow is not installed in either environment)
- No xxd-based C array conversion scripts beyond what AutoRole already has

## 4. Should dirty/source be used as reference only (not copied)?

**Yes — use as read-only reference only.** Do not copy anything from dirty source.

Rationale:
- All relevant code is already in AutoRole or is a lagging duplicate.
- Dirty source has no Phase 4.0 artifacts (model generation, profiling firmware, TFLite export).
- AutoRole's firmware is more recent (includes Phase 3.9 updates).
- Copying from dirty source risks reintroducing older bugs or outdated configurations.

## 5. Verdict on dirty/source

**The dirty/source repo is not relevant for Phase 4.0.**

It is a historical snapshot that lags AutoRole by several phases. It contains no model export code, no TFLM integration, no profiler firmware, and no TFLite conversion capability that is not already present (and equally incomplete) in AutoRole.

**Recommendation**: Proceed with Phase 4.0 using AutoRole as the sole working context. The dirty/source repo can be archived or ignored for hardware profiling work.