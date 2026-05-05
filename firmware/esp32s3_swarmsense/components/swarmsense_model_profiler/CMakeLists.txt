idf_component_register(
    SRCS "swarmsense_model_profiler.cpp"
    INCLUDE_DIRS "include"
    REQUIRES
        esp_timer
        heap
        freertos
        esp-tflite-micro
)

# Model selection: -DAUTOROE_MODEL_PROFILER_MODEL=<model>
# Options:
#   FP32 models:
#     SINE          - sine_hello_world (smoke test, ~20 params)
#     CNN1D_SMALL   - CNN1D small float32 (~3880 params, ~19KB)
#     CNN1D_SMALL_PAMAP2_FLOAT32 - CNN1D small PAMAP2 float32 (9,132 params, ~42KB)
#     DSCNN_V2_SMALL - DS-CNN v2 small float32 (~3284 params, ~16KB)
#   INT8 models (TF 2.15.1 - recommended):
#     CNN1D_SMALL_PAMAP2_INT8_TF215 - CNN1D small PAMAP2 INT8 (~17KB, TF 2.15.1)
#   INT8 models (legacy / Phase 4.4):
#     CNN1D_SMALL_INT8   - CNN1D small INT8, UCI-HAR shape 128x9 (~9KB)
#     CNN1D_TINY_INT8    - CNN1D tiny INT8 (~9040 bytes)
#     CNN1D_SMALL_PAMAP2_INT8 - CNN1D small PAMAP2 INT8 (artifact is Float32, misleading name)
#     DSCNN_V2_SMALL_INT8 - DS-CNN v2 small INT8 (~10776 bytes)
#     DSCNN_V2_TINY_INT8  - DS-CNN v2 tiny INT8 (~10848 bytes)
#   INT8 models (Phase 4.4-v3d - memory-safe):
#     DSCNN_MEMSAFE_STRIDE2_INT8  - stride2 at first DWConv, peak 144KB
#     DSCNN_MEMSAFE_MICRO_INT8     - stride2 + filters 64->32, peak 72KB
#     DSCNN_MEMSAFE_TINY_STRIDE4_INT8 - stride4 at first DWConv, peak 72KB
#
# Default: CNN1D_SMALL_PAMAP2_INT8_TF215 (Phase 4.16h target)

set(AUTOROE_MODEL_PROFILER_MODEL "CNN1D_SMALL_PAMAP2_INT8_TF215" CACHE STRING "Model to build")

if(AUTOROE_MODEL_PROFILER_MODEL STREQUAL "SINE")
    set(MODEL_DATA_DIR "model_data")
    set(MODEL_NAME "sine_hello_world")
    set(QUANTIZATION "none")

elseif(AUTOROE_MODEL_PROFILER_MODEL STREQUAL "CNN1D_SMALL")
    set(MODEL_DATA_DIR "model_data/cnn1d_small")
    set(MODEL_NAME "cnn1d")
    set(QUANTIZATION "float32")

elseif(AUTOROE_MODEL_PROFILER_MODEL STREQUAL "CNN1D_SMALL_PAMAP2_FLOAT32")
    set(MODEL_DATA_DIR "model_data/cnn1d_small_pamap2_int8")
    set(MODEL_NAME "cnn1d_small_pamap2")
    set(QUANTIZATION "float32")

elseif(AUTOROE_MODEL_PROFILER_MODEL STREQUAL "DSCNN_V2_SMALL")
    set(MODEL_DATA_DIR "model_data/dscnn_v2_small")
    set(MODEL_NAME "ds_cnn")
    set(QUANTIZATION "float32")

elseif(AUTOROE_MODEL_PROFILER_MODEL STREQUAL "CNN1D_SMALL_INT8")
    set(MODEL_DATA_DIR "model_data/cnn1d_small_int8")
    set(MODEL_NAME "cnn1d")
    set(QUANTIZATION "int8")

elseif(AUTOROE_MODEL_PROFILER_MODEL STREQUAL "CNN1D_TINY_INT8")
    set(MODEL_DATA_DIR "model_data/cnn1d_tiny_int8")
    set(MODEL_NAME "cnn1d_tiny")
    set(QUANTIZATION "int8")

elseif(AUTOROE_MODEL_PROFILER_MODEL STREQUAL "DSCNN_V2_SMALL_INT8")
    set(MODEL_DATA_DIR "model_data/dscnn_v2_small_int8")
    set(MODEL_NAME "ds_cnn")
    set(QUANTIZATION "int8")

elseif(AUTOROE_MODEL_PROFILER_MODEL STREQUAL "DSCNN_V2_TINY_INT8")
    set(MODEL_DATA_DIR "model_data/dscnn_v2_tiny_int8")
    set(MODEL_NAME "ds_cnn_tiny")
    set(QUANTIZATION "int8")

elseif(AUTOROE_MODEL_PROFILER_MODEL STREQUAL "DSCNN_MEMSAFE_STRIDE2_INT8")
    set(MODEL_DATA_DIR "model_data/dscnn_memsafe_stride2_int8")
    set(MODEL_NAME "ds_cnn_memsafe_stride2")
    set(QUANTIZATION "int8")

elseif(AUTOROE_MODEL_PROFILER_MODEL STREQUAL "DSCNN_MEMSAFE_MICRO_INT8")
    set(MODEL_DATA_DIR "model_data/dscnn_memsafe_micro_int8")
    set(MODEL_NAME "ds_cnn_memsafe_micro")
    set(QUANTIZATION "int8")

elseif(AUTOROE_MODEL_PROFILER_MODEL STREQUAL "DSCNN_MEMSAFE_TINY_STRIDE4_INT8")
    set(MODEL_DATA_DIR "model_data/dscnn_memsafe_tiny_stride4_int8")
    set(MODEL_NAME "ds_cnn_memsafe_stride4")
    set(QUANTIZATION "int8")

elseif(AUTOROE_MODEL_PROFILER_MODEL STREQUAL "CNN1D_SMALL_PAMAP2_INT8_TF215")
    set(MODEL_DATA_DIR "model_data/cnn1d_small_pamap2_int8_tf215")
    set(MODEL_NAME "cnn1d_small_pamap2_int8_tf215")
    set(QUANTIZATION "int8")

elseif(AUTOROE_MODEL_PROFILER_MODEL STREQUAL "NAS_CNN1D_32_2_5_INT8")
    set(MODEL_DATA_DIR "model_data/nas_cnn1d_32_2_5_int8")
    set(MODEL_NAME "nas_cnn1d_32_2_5")
    set(QUANTIZATION "int8")

elseif(AUTOROE_MODEL_PROFILER_MODEL STREQUAL "CNN1D_SMALL_PAMAP2_INT8")
    set(MODEL_DATA_DIR "model_data/cnn1d_small_pamap2_int8")
    set(MODEL_NAME "cnn1d_small_pamap2")
    set(QUANTIZATION "int8")

else()
    message(FATAL_ERROR "Unknown AUTOROE_MODEL_PROFILER_MODEL: ${AUTOROE_MODEL_PROFILER_MODEL}. Valid options: SINE, CNN1D_SMALL, CNN1D_SMALL_PAMAP2_FLOAT32, CNN1D_SMALL_PAMAP2_INT8_TF215, CNN1D_SMALL_PAMAP2_INT8, DSCNN_V2_SMALL, CNN1D_SMALL_INT8, CNN1D_TINY_INT8, DSCNN_V2_SMALL_INT8, DSCNN_V2_TINY_INT8, DSCNN_MEMSAFE_STRIDE2_INT8, DSCNN_MEMSAFE_MICRO_INT8, DSCNN_MEMSAFE_TINY_STRIDE4_INT8")
endif()

message(STATUS "Model Profiler Model: ${AUTOROE_MODEL_PROFILER_MODEL}")
message(STATUS "Model data directory: ${MODEL_DATA_DIR}")
message(STATUS "Model name: ${MODEL_NAME}")
message(STATUS "Quantization: ${QUANTIZATION}")

# Add model_data directory to include path
target_include_directories(${COMPONENT_TARGET} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/${MODEL_DATA_DIR}")

# Build model_data.cc from selected model directory
set(MODEL_DATA_CC "${CMAKE_CURRENT_SOURCE_DIR}/${MODEL_DATA_DIR}/model_data.cc")
if(EXISTS "${MODEL_DATA_CC}")
    target_sources(${COMPONENT_TARGET} PRIVATE "${MODEL_DATA_CC}")
else()
    message(FATAL_ERROR "model_data.cc not found at ${MODEL_DATA_CC}")
endif()

# Pass quantization type to C++ code
if(QUANTIZATION STREQUAL "int8")
    target_compile_options(${COMPONENT_TARGET} PRIVATE -DUSE_INT8_QUANTIZATION)
endif()
