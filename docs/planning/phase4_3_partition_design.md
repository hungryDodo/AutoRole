# Phase 4.3 Partition Table Redesign

**Date:** 2026-05-02
**Phase:** 4.3 - Partition Table Redesign + Communication Protocol Baseline
**Purpose:** Document partition table redesign rationale and flash layout for ESP32-S3 4MB flash

---

## 1. Current Partition Problem

### 1.1 The Danger: 1MB App Partition with 987KB Binary

Phase 4.2c showed that the CNN1D binary is approximately **987KB** in a **1MB (0x100000) app partition**. This leaves only **~2% free space** (approximately 13KB), which is dangerous because:

1. **No room for model arena growth**: TFLM inference requires a model-specific heap arena. Profiling builds that instrument memory allocation may temporarily expand the arena beyond compile-time estimates.

2. **DS-CNN FP32 would be similar size**: The DeepSCNN FP32 model binary would likely be in the same size class, meaning the release build has the same problem.

3. **Flash sector alignment risk**: ESP32 flash erases happen in 4KB sectors. A partition that appears to "fit" may still fail if the binary size approaches the partition boundary due to sector alignment requirements during writes.

4. **No OTA rollback safety margin**: If OTA updates are ever needed, the new binary must fit alongside the running one. With 2% free, there is no margin for the dual-bank requirement.

5. **Bootloader metadata may grow**: The `phy_init` and `otadata` partitions assume a standard layout. If bootloader is recompiled with different options, metadata sizes change but offsets in the partition table do not.

### 1.2 Binary Size Breakdown

| Component | Estimated Size | Notes |
|-----------|---------------|-------|
| CNN1D binary (Phase 4.2c) | ~987 KB | Measured from `.bin` file |
| Free space in 1MB partition | ~13 KB | 2% free |
| Model arena (TFLM) | 64KB configured | Grows at runtime |
| Safety margin needed | ~50 KB | For profiling, debugging symbols, arena spikes |

**Conclusion**: A 1MB app partition for a ML-enabled binary with active profiling is a build-time failure waiting to happen. 2MB is the minimum safe size; 3MB is recommended for profiler builds.

---

## 2. Profiler Build Partition: Why 3MB

### 2.1 Profiler Build Overheads

A profiler build (enabled via `CONFIG_AUTOROE_MODEL_PROFILER_ENABLE=y`) adds:

| Overhead Source | Size Estimate | Notes |
|-----------------|---------------|-------|
| Debug symbols (stripped binary) | +50-150 KB | DWARF info for stack traces |
| Extra TFLM logging ops | +20-40 KB | Profiler instrumentation |
| Per-inference timing buffers | +10-20 KB | Cycle counting |
| Model arena profiling overhead | +20-50 KB | Arena boundary checking |
| Extra ASSERT / error paths | +10-20 KB | Sanity checks enabled in debug |

**Total profiler overhead**: ~110-280 KB above the release binary, making a ~1.1MB release binary become ~1.2-1.3MB in profiler mode.

### 2.2 3MB Selection Rationale

- **2MB (0x200000)**: Minimum safe — covers profiler overhead with some margin, but leaves no room for the optional model data partition.
- **3MB (0x300000)**: Recommended for profiler builds. Provides:
  - Room for profiler build binary (~1.2-1.3MB)
  - Room for DS-CNN FP32 variant (~1.2MB)
  - Room for optional model data partition (up to 1MB for large models)
  - ~1.7-1.8MB free after binary — safe for future expansion

---

## 3. Release Build Partition: Why 2MB

### 3.1 Release Build Optimizations

A release build (profiler disabled) removes:
- Debug symbols (stripped binary)
- Profiler instrumentation
- Extra logging and assertions

Expected release binary size: ~950KB-1.1MB (CNN1D or DS-CNN FP32), leaving approximately **~950KB-1MB free** in a 2MB partition.

### 3.2 2MB Selection Rationale

- **Safe margin**: ~1MB free provides ample headroom for binary size growth during model iterations
- **No model data partition**: In the release configuration, model weights are embedded in the app binary (`model_data` section). No separate FAT partition needed.
- **Standard Espressif size**: 2MB app partitions are a standard option in ESP-IDF (`menuconfig` -> `Bootloader config` -> `App partition table`)

---

## 4. Partition Table Selection Mechanisms

### 4.1 Via idf.py (Command Line)

To select a specific partition table at build time:

```bash
# Profiler build
idf.py -D PARTITION_TABLE_CUSTOM_FILE=partitions_profiler.csv build

# Release build
idf.py -D PARTITION_TABLE_CUSTOM_FILE=partitions_release.csv build
```

Or set the `PARTITION_TABLE_CUSTOM_FILE` environment variable:

```bash
export PARTITION_TABLE_CUSTOM_FILE=/path/to/partitions_profiler.csv
idf.py build
```

### 4.2 Via sdkconfig.defaults

Add to `sdkconfig.defaults`:

```
CONFIG_PARTITION_TABLE_CUSTOM=y
# CONFIG_PARTITION_TABLE_CUSTOM_APP_FLASH_SIZE must also be set
CONFIG_PARTITION_TABLE_CUSTOM_APP_FLASH_SIZE_2MB=y
CONFIG_PARTITION_TABLE_CUSTOM_FILENAME="partitions_profiler.csv"
```

Note: The exact config name for custom partition file varies by ESP-IDF version. Check with `idf.py reconfigure` and search for `PARTITION_TABLE_CUSTOM`.

### 4.3 Verifying Partition Table

#### Linux / macOS

```bash
# List partitions from the built binary
idf.py partition list

# Or use esptool to read the partition table from flash
python3 /path/to/esptool.py read_flash 0x8000 0x1000 partition_table.bin
```

#### Windows

```powershell
# Using idf.py (works on Windows)
idf.py partition list

# Using esptool via Python
python.exe -m esptool --port COM3 read_flash 0x8000 0x1000 partition_table.bin
```

### 4.4 Reading Flash Layout with esptool

```bash
# Read and display partition table from device
python3 esptool.py --chip esp32s3 --port /dev/ttyUSB0 read_flash 0x8000 0x1000 pt.bin
python3 esptool.py dump_table pt.bin

# Or verify the partition table is correct before flashing
idf.py partition list
```

On first flash, the partition table is written to flash at offset `0x8000`. On subsequent flashes, the partition table persists unless explicitly erased.

---

## 5. Tradeoffs: OTA vs Non-OTA, Separate Model Partition vs Embedded

### 5.1 OTA vs Non-OTA

| Factor | Non-OTA (Current) | OTA |
|--------|-------------------|-----|
| **Flash layout** | Single app partition | Two app partitions (factory + ota_0) |
| **Binary size** | Fits in 1MB | Needs 2x app size for dual bank |
| **Update mechanism** | Serial flash only | Over-the-air update |
| **Safety** | Single failure point | Rollback possible |
| **Complexity** | Simple | Requires OTA partition scheme |

**Current decision**: Non-OTA for Phase 4.x. The 1MB -> 2MB partition upgrade is primarily to address binary size, not OTA capability.

### 5.2 Separate Model Data Partition vs Embedded

| Factor | Separate model partition (FAT) | Embedded in app binary |
|--------|-------------------------------|------------------------|
| **App binary size** | Smaller | Larger by model size |
| **Model update** | Can update model without reflashing app | Requires full app reflash |
| **Flash wear** | FAT partition may wear unevenly | Evenly distributed |
| **Boot time** | Must mount FAT, find file | Model loaded from flash directly |
| **Complexity** | Requires file system code (esp_vfs_fat) | Zero extra code |
| **Suitable for** | Large models (>1MB), frequent updates | Models <1MB, infrequent changes |

**Current decision for release**: Embedded model weights in app binary. The CNN1D (~987KB binary) fits in a 2MB partition with room to spare. No FAT overhead needed.

**Current decision for profiler**: Optional 1MB model partition available for cases where a separate large model file is desired (e.g., DS-CNN FP32 variant too large to embed).

---

## 6. ESP32-S3 4MB Flash Layout

### 6.1 Standard Flash Layout (4MB / 0x400000)

| Offset | Size | Name | Purpose |
|--------|------|------|---------|
| 0x0000 | 0x1000 | **bootloader** | First-stage bootloader |
| 0x1000 | 0x4000 | **bootloader** (extended) | Additional bootloader data |
| 0x5000 | 0x3000 | **reserved** | Internal use by ROM |
| 0x8000 | 0x1000 | **partition table** | Partition table copy 1 |
| 0x9000 | 0x1000 | **partition table** | Partition table copy 2 (mirror) |
| 0x9000 | varies | **nvs** | Non-volatile storage |
| 0xd000 | varies | **phy_init** | RF calibration data |
| 0xe000 | varies | **app (factory)** | Application partition |

**Note**: The bootloader occupies 0x0000 to 0x1000 (4KB), but the actual bootable image may extend beyond. The partition table has two copies at 0x8000 and 0x9000.

### 6.2 Updated Flash Layout with New Partitions

#### Profiler Build (3MB app + optional 1MB model)

| Offset | Size | Name | Notes |
|--------|------|------|-------|
| 0x0000 | 0x1000 | bootloader | |
| 0x1000 | 0x4000 | bootloader (extra) | |
| 0x5000 | 0x3000 | reserved | |
| 0x8000 | 0x1000 | partition table | Copy 1 |
| 0x9000 | 0x4000 | **nvs** | 16KB NVS |
| 0xd000 | 0x1000 | **phy_init** | 4KB RF cal |
| 0xe000 | 0x300000 | **factory** (app) | 3MB profiler app |
| 0x30e000 | 0x100000 | **model** (fat) | 1MB model data (optional) |
| 0x40e000 | end of flash | unused | ~1.7MB remaining |

#### Release Build (2MB app, no model partition)

| Offset | Size | Name | Notes |
|--------|------|------|-------|
| 0x0000 | 0x1000 | bootloader | |
| 0x1000 | 0x4000 | bootloader (extra) | |
| 0x5000 | 0x3000 | reserved | |
| 0x8000 | 0x1000 | partition table | Copy 1 |
| 0x9000 | 0x4000 | **nvs** | 16KB NVS |
| 0xd000 | 0x1000 | **phy_init** | 4KB RF cal |
| 0xe000 | 0x200000 | **factory** (app) | 2MB release app |
| 0x20e000 | end of flash | unused | ~3.7MB remaining |

---

## 7. Flash Map Summary (ESP32-S3)

```
0x0000  +------------------+
        |    bootloader    |  0x1000 (4KB) — first stage
0x1000  +------------------+
        | bootloader ext  |  0x4000 (16KB) — extended
0x5000  +------------------+
        |    reserved     |  0x3000 (12KB) — ROM internal
0x8000  +------------------+
        | partition table |  0x1000 (4KB) — copy 1
0x9000  +------------------+
        |      nvs        |  0x4000 (16KB) — offset 0x9000
0xd000  +------------------+
        |    phy_init     |  0x1000 (4KB) — RF cal data
0xe000  +------------------+
        | factory (app)   |  varies (1M/2M/3M) — offset 0xe000
        |                 |
        |   model (fat)   |  varies (optional) — after app
        |                 |
0x400000+------------------+
        |    end flash    |  4MB total
```

**Key offsets to remember**:
- `0x1000` = bootloader
- `0x8000` = partition table
- `0x9000` = nvs (when nvs starts at 0x9000)
- `0xd000` = phy_init
- `0xe000` = factory app partition start

---

## 8. Files Produced

| File | Purpose |
|------|---------|
| `partitions_profiler.csv` | 3MB app + optional 1MB model partition |
| `partitions_release.csv` | 2MB app, weights embedded |
| `sdkconfig.defaults` (updated) | Add partition selection config |

---

## 9. Next Steps

1. **Update `sdkconfig.defaults`** to include partition table file selection:
   ```
   CONFIG_PARTITION_TABLE_CUSTOM_FILENAME="partitions_profiler.csv"
   ```

2. **Verify build**: Run `idf.py reconfigure` and `idf.py build` with each partition table to ensure binary fits.

3. **Update flash script** (`scripts/flash_node.ps1`) to specify partition table via `-D PARTITION_TABLE_CUSTOM_FILE`.

4. **Consider OTA**: If OTA is needed in future, switch from `factory` single app to `app` type with `ota_0`/`ota_1` partitions.

---

*Document produced by Partition Agent, Phase 4.3*
