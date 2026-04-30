# GitHub Clean Export Worklog

Generated: 2026-04-29

## Workstream A: Directory Audit

### Directory Sizes (top 50 by size)
```
4.0K	./.env
4.0K	./.gitignore
4.0K	./Dockerfile
4.0K	./docker-compose.yml
4.0K	./experiments
8.0K	./AGENTS.md
8.0K	./PLAN.md
8.0K	./README.md
8.0K	./SPEC.md
44K	./edge_gateway
56K	./.pytest_cache
100K	./esp32_firmware
104K	./legacy
960K	./docs
1.2M	./tests
2.3M	./swarm_sense
76M	./swarm_firmware
97M	./.git
142M	./firmware
338M	./.claude
13G	./datasets
395G	./llms
```

### Large Files (>10MB, .git excluded)
```
./.claude/downloads/claude-2.1.83-linux-x64
./.claude/downloads/claude-2.1.100-linux-x64
./.claude/projects/-home-appuser-projects-swarm-research/da8e4dba-dd31-49f1-91b2-f5efcb93da6b.jsonl
./llms/Llama-3.2-1B-Instruct/model.safetensors
./llms/Llama-3.2-3B-Instruct/model-00001-of-00002.safetensors
./llms/Llama-3.2-3B-Instruct/original/consolidated.00.pth
./llms/Llama-3.2-1B-Instruct/original/consolidated.00.pth
./llms/Llama-3.2-1B/model.safetensors
./llms/Qwen3-14B/tokenizer.json
./llms/Qwen3-14B/model-00001-of-00008.safetensors
... (8 model shards for Qwen3-14B)
./llms/Qwen3-8B/tokenizer.json
./llms/Qwen3-8B/model-0000*-of-00005.safetensors (5 shards)
./llms/Qwen2.5-3B-Instruct/model-0000*-of-00002.safetensors (2 shards)
./llms/Qwen2.5-7B-Instruct/model-0000*-of-00004.safetensors (4 shards)
./llms/Llama-3.1-8B-Instruct/model-0000*-of-00004.safetensors (4 shards)
./llms/Llama-3.2-1B/original/consolidated.00.pth
./llms/Llama-2-7b-chat/model-0000*-of-00003.safetensors (3 shards)
./llms/Llama-2-7b-chat-hf/model-0000*.safetensors + pytorch_model-*.bin (2+2 files)
./llms/Qwen2.5-1.5B-Instruct/model.safetensors
./llms/Qwen2.5-0.5B-Instruct/model.safetensors
./llms/TinyLlama-1.1B-Chat-v1.0-fp4-bnb/model.safetensors
./llms/TinyLlama-1.1B-Chat-v1.0-nf4-bnb/model.safetensors
./llms/TinyLlama-1.1B-Chat-v1.0-nf4nd-bnb/model.safetensors
./llms/TinyLlama-1.1B-Chat-v1.0/model.safetensors
./llms/Qwen3-0.6B/tokenizer.json + model.safetensors
./llms/Qwen3-4B/tokenizer.json + model-0000*-of-00003.safetensors (3 shards)
./llms/gguf_model/qwen_8b/qwen-3-8b-*.gguf (q8_0, q4_k_m, f16, q5_k_m)
./llms/gguf_model/llama_3b/llama-3.2-3b-*.gguf (q8_0, f16, q4_k_m, q5_k_m)
./llms/gguf_model/qwen_3b/qwen-2.5-3b-*.gguf (q4_k_m, q5_k_m, f16, q8_0)
./llms/gguf_model/llama_8b/llama-3.1-8b-*.gguf (q5_k_m, q8_0, q4_k_m, f16)
./llms/gguf_model/qwen_4b/qwen-3-4b-*.gguf (q8_0, f16, q4_k_m, q5_k_m)
./llms/flan-t5-xl/tf_model-00002-of-00002.h5
./llms/flan-t5-xl/model-00001-of-00002.safetensors
./llms/flan-t5-xl/flax_model-00002-of-00002.msgpack
./llms/flan-t5-xl/pytorch_model-00002-of-00002.bin
./llms/flan-t5-xl/flax_model-00001-of-00002.msgpack
./llms/flan-t5-xl/tf_model-00001-of-00002.h5
./llms/flan-t5-xl/model-00002-of-00002.safetensors
./llms/flan-t5-xl/pytorch_model-00001-of-00002.bin
./datasets/USC_HAD/USC-HAD.zip
./datasets/MotionSense/archive.zip
./datasets/UCI_HAR/human+activity+recognition+using+smartphones.zip
./datasets/UCI_HAR/UCI HAR Dataset.zip
./datasets/MHEALTH/mhealth+dataset.zip
./datasets/WISDM/WISDM_ar_latest.tar.gz
./datasets/PAMAP2/pamap2+physical+activity+monitoring.zip
./datasets/PAMAP2/PAMAP2_Dataset.zip
... (many dataset archives and log files)
```

### Build Artifacts / Compiled Files
```
Firmware build artifacts:
  ./firmware/esp32s3_swarmsense/build/
    - swarmsense.elf, swarmsense.bin, swarmsense.map
    - partition_table/partition-table.bin
    - bootloader/bootloader.elf, bootloader.bin, bootloader.map
    - esp-idf/*.a (mbedtls, freertos, lwip, soc, hal, driver, etc.)
    - esp-idf/esp_timer/libesp_timer.a
    - esp-idf/esp_wifi/libesp_wifi.a
    - esp-idf/mbedtls/mbedtls/library/libmbedtls.a
    - CMakeFiles/3.26.4/CMakeDetermineCompilerABI_C.bin
    - CMakeDetermineCompilerABI_CXX.bin

  ./swarm_firmware/host_sim/build/
    - host_sim.elf, host_sim.bin, host_sim.map
    - qemu_efuse.bin, qemu_flash.bin
    - partition_table/partition-table.bin
    - bootloader/bootloader.elf, bootloader.bin, bootloader.map
    - esp-idf/*.a (similar ESP-IDF stack)
    - CMakeFiles/3.26.4/CMakeDetermineCompilerABI_*.bin

Python bytecode (many .pyc files):
  ./tests/__pycache__/ (70+ .pyc files)
  ./swarm_sense/experiments/*/__pycache__/ (multiple experiment dirs)
  ./swarm_sense/models/__pycache__/
  ./swarm_sense/datasets/__pycache__/
  ./swarm_sense/__pycache__/
  ./swarm_firmware/host_sim/tests/**/__pycache__/
  ./.claude/plugins/cache/planning-with-files/**/__pycache__/
```

### Problem Directories
```
./tests/__pycache__/
./firmware/esp32s3_swarmsense/build/
./swarm_firmware/host_sim/build/
./swarm_firmware/host_sim/tests/host/__pycache__/
./swarm_firmware/host_sim/tests/__pycache__/
./swarm_firmware/host_sim/tests/target/__pycache__/
./.claude/plugins/cache/planning-with-files/planning-with-files/2.35.0/tests/__pycache__/
./.claude/plugins/marketplaces/planning-with-files/tests/__pycache__/
./llms/
./swarm_sense/experiments/communication_rounds/__pycache__/
./swarm_sense/experiments/model_family/__pycache__/
./swarm_sense/experiments/representation_rate_distortion/__pycache__/
./swarm_sense/experiments/configs/__pycache__/
./swarm_sense/experiments/specialist_routing/__pycache__/
./swarm_sense/experiments/analysis/__pycache__/
./swarm_sense/experiments/selective_communication/__pycache__/
./swarm_sense/experiments/profiling_batch/__pycache__/
./swarm_sense/experiments/common/__pycache__/
./swarm_sense/models/__pycache__/
./swarm_sense/__pycache__/
./swarm_sense/export/model/host_smoke/__pycache__/
./swarm_sense/export/model/__pycache__/
./swarm_sense/export/router/__pycache__/
./swarm_sense/protocols/gossip/__pycache__/
./swarm_sense/datasets/parsers/__pycache__/
./swarm_sense/datasets/__pycache__/
./swarm_sense/.pytest_cache/
./datasets/
./.pytest_cache/
```

### File Counts
- .py files: 211
- .c files: 34
- .h files: 21
- .md files: 710

### Key Observations

1. **Massive external storage directories**: `llms/` (395GB) and `datasets/` (13GB) are already excluded from the export via `.gitignore` rules (`/llms/` and `/datasets/`), but their presence dominates disk usage. These are read-only data assets that should remain external.

2. **Claude Code plugin cache**: `.claude/` is 338MB and contains downloaded Claude binaries and plugin cache. This should be excluded from export but is NOT currently covered by `.gitignore`.

3. **Firmware build artifacts**: `firmware/esp32s3_swarmsense/build/` and `swarm_firmware/host_sim/build/` contain compiled firmware binaries and static libraries. The `.gitignore` does cover `firmware/**/build/` but the `.a` library files and `.bin`/`.elf` outputs are large and IDE-generated.

4. **Python __pycache__ directories**: Over 30 `__pycache__/` directories exist throughout the tree. `.gitignore` covers `*.py[cod]` but not the directory forms. This creates noise in exports.

5. **Downloaded LLM artifacts in .claude**: The `.claude/downloads/` directory contains Claude CLI binaries (2.1.83 and 2.1.100) which are not source code.

6. **datasets/ zip archives**: Multiple dataset archives (USC-HAD.zip, PAMAP2_Dataset.zip, UCI HAR Dataset.zip, etc.) total several GB. The directory is gitignored but the files remain in the working tree.

7. **Project has good existing `.gitignore`** for most build artifacts (ESP-IDF build/, firmware/**/*.bin, *.pyc, pytest_cache, outputs/, artifacts/, runs/, etc.), but gaps exist for `.claude/` directory and `__pycache__/` directories.

8. **Project type**: Research repository for TinyML distributed sensing — contains Python research code (211 .py files), C/C++ firmware for ESP32-S3 (34 .c, 21 .h), and documentation (710 .md files, likely including worklog/planning files).

9. **Firmware structure**: Two firmware variants — `esp32_firmware/` (legacy), `firmware/esp32s3_swarmsense/` (current Phase 3 target), and `swarm_firmware/host_sim/` (QEMU simulation).

10. **Source code vs. data**: The actual source code footprint is small (~5-10MB) relative to the 400GB total. A clean export should focus on the `swarm_sense/`, `firmware/`, `swarm_firmware/`, `tests/`, and root-level Python/config files.
