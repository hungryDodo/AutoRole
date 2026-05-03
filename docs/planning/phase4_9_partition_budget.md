# Phase 4.9 Flash / Partition Layout Design

**Date:** 2026-05-03
**Target:** ESP32-S3 (8MB Flash, 8MB PSRAM, 512KB SRAM)

## Partition Profile Comparison

| Profile | App Size | backbone_model | role_heads | role_registry | nvs | Total App+Data |
|---------|----------|----------------|------------|--------------|-----|----------------|
| **Profiler** | 3MB | 1MB FAT | 1MB FAT | 64KB NVS | 256KB | 5.3MB |
| **AutoRole Multi-Model** | 2MB | 1MB FAT | 1MB FAT | 64KB NVS | 256KB | 4.3MB |
| **Release Compact** | 1.5MB | 512KB FAT | 512KB FAT | 32KB NVS | 128KB | 2.7MB |

## Current 1MB Partition Risk

**Issue:** CNN1D binary is ~987KB, which **does not fit** in a 1MB `factory` partition.

```
Current partitions_autorole.csv (2MB factory):
factory:      0xE000, 0x200000 (2MB = 2097152 bytes)
CNN1D binary: ~987KB (fits with room to spare)
```

**Risk:** If TFLM symbols + CNN1D model + profiler data exceed 2MB, build fails.

**Mitigation:** Use `partitions_profiler.csv` with 3MB `factory` for development.

## 3MB App Profiling Option

Using `partitions_profiler.csv`:

```
Name,       Type, SubType, Offset,  Size,
nvs,        data, nvs,     0x9000,  0x4000,
phy_init,   data, phy,     0xd000,  0x1000,
factory,    app,  factory, 0xe000,  0x300000,  (3MB for profiling)
model,      data, fat,     ,        0x100000,  (1MB for model)
```

**Benefit:** 3MB app partition accommodates TFLM + CNN1D + profiling overhead.

## AutoRole Multi-Model Partition Layout

Using `partitions_autorole.csv` (recommended for v3):

```
Name,         Type, SubType, Offset,   Size,     Flags
nvs,          data, nvs,     0x9000,  0x40000,           (256KB NVS)
phy_init,     data, phy,     0xd000,  0x1000,            (4KB PHY)
factory,      app,  factory, 0xe000,  0x200000,           (2MB app — release)
backbone_model, data, fat,   ,        0x100000,           (1MB FAT — shared backbone)
role_heads,   data, fat,     ,        0x100000,           (1MB FAT — all role heads)
role_registry, data, nvs,    ,        0x10000,            (64KB NVS — role assignments)
```

## Release Compact Partition Layout

Using `partitions_autorole_release.csv` (target: production):

```
Name,         Type, SubType, Offset,   Size,     Flags
nvs,          data, nvs,     0x9000,  0x20000,           (128KB NVS)
phy_init,     data, phy,     0xd000,  0x1000,            (4KB PHY)
factory,      app,  factory, 0xe000,  0x180000,          (1.5MB app — compact)
backbone_model, data, fat,   ,        0x80000,           (512KB FAT)
role_heads,   data, fat,     ,        0x80000,           (512KB FAT)
role_registry, data, nvs,    ,        0x8000,            (32KB NVS)
```

## Flash Address Map (ESP32-S3)

```
0x1000        : Bootloader
0x8000        : Partition table
0x9000        : NVS
0xD000        : PHY init
0xE000        : factory app (2MB or 3MB)
0x300000      : backbone_model FAT (1MB)  [partitions_autorole]
0x400000      : role_heads FAT (1MB)       [partitions_autorole]
0x500000      : role_registry NVS (64KB)   [partitions_autorole]
0x510000      : Spare (remainder)
```

## Model Partition Loading (Future)

If models exceed Flash budget, load from external storage:

1. **SD Card option** — Models on SD card, loaded via SPI
2. **OTA model update** — Download new models over network
3. **Dual-bank Flash** — Partition Flash into boot + model regions

Current 2MB app + 2MB model storage is sufficient for:
- ~10 CNN1D-sized models in Flash
- Or ~6 role heads + 1 backbone

## Partition CSV Files

| File | Purpose |
|------|---------|
| `partitions.csv` | Default ESP-IDF starter |
| `partitions_autorole.csv` | AutoRole multi-model (2MB app) |
| `partitions_autorole_release.csv` | AutoRole compact release |
| `partitions_profiler.csv` | Profiling build (3MB app, 1MB model) |
| `partitions_release.csv` | Minimal release config |

## Partition Selection at Build Time

```bash
# Profiling build
idf.py -D ESPTOOLPY_PARTITIONS_JSON=partitions_profiler.csv build

# Release build
idf.py -D ESPTOOLPY_PARTITIONS_JSON=partitions_autorole_release.csv build

# Default (autorole multi-model)
idf.py -D ESPTOOLPY_PARTITIONS_JSON=partitions_autorole.csv build
```

## 1MB Partition Risk Summary

| Binary | Size | 1MB Limit | 2MB Limit | 3MB Limit |
|--------|------|-----------|-----------|-----------|
| CNN1D_SMALL | ~300KB | OK | OK | OK |
| CNN1D_FULL | ~500KB | OK | OK | OK |
| DSCNN_MEMSAFE | ~400KB | OK | OK | OK |
| CNN1D (current) | ~987KB | RISK | OK | OK |
| TFLM + CNN1D + overhead | ~1.4MB | FAIL | OK | OK |

**Recommendation:** Always use `partitions_profiler.csv` or `partitions_autorole.csv` (both have 2MB+ app partitions). Only use 1.5MB release partition after verifying binary size fits.