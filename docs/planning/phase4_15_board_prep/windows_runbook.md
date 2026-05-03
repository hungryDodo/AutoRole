# Phase 4.15 Windows Board Runbook

## Step 1: Update Partition Table
```
cp firmware/partitions_autorole.csv → ESP-IDF project
idf.py set-target esp32s3
menuconfig → Partition Table → Custom partition table
Confirm: app partition = 3MB (0x300000)
```

## Step 2: INT8 Model Test (Priority P0)
Test CNN1D_SMALL_INT8 (already available):
```
model = CNN1D_SMALL()
arena = allocate(64KB)
success = model.AllocateTensors(arena)
elapsed_us = model.Invoke()
```

Expected: latency ~38.6ms, arena 64KB.

If backbone+head from Phase 4.15 is available, also test:
- backbone_int8 + general_head_int8 (combined ~35.3 KB)

## Step 3: PSRAM Arena vs SRAM Arena (Priority P1)
Config A: arena in internal SRAM
Config B: arena in PSRAM (heap_caps_malloc MALLOC_CAP_SPIRAM)

Measure invoke_us for each. Confirm SRAM 3-4× faster than PSRAM.

## Step 4: Flash Model Storage + Role Switch (Priority P2)
Flash backbone (33.8 KB) + 3 role heads (1.55 KB each) to role_heads partition.
Test model_switch_role(ROLE_LOC_WRIST) timing.
Target: < 5ms.

## Pre-flight Checklist
- [ ] Backbone model .tflite loaded
- [ ] Role heads .tflite files present
- [ ] UART injector --demo-subject flag tested
- [ ] Partition CSV matches what's in flash
- [ ] PSRAM heap allocated and tested