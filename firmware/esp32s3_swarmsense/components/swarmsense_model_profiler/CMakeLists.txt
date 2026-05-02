idf_component_register(
    SRCS "swarmsense_model_profiler.cpp"
    INCLUDE_DIRS "include"
    REQUIRES
        esp_timer
        heap
        freertos
        esp-tflite-micro
)

# Model selection: -DAUTOROE_MODEL_PROFILER_MODEL=DSCNN_V2_SMALL
# Options: SINE, DSCNN_V2_SMALL, CNN1D_SMALL
# Default: DSCNN_V2_SMALL

set(AUTOROE_MODEL_PROFILER_MODEL "DSCNN_V2_SMALL" CACHE STRING "Model to build")

if(AUTOROE_MODEL_PROFILER_MODEL STREQUAL "SINE")
    set(MODEL_DATA_DIR "model_data")
    set(MODEL_NAME "sine_hello_world")
elseif(AUTOROE_MODEL_PROFILER_MODEL STREQUAL "CNN1D_SMALL")
    set(MODEL_DATA_DIR "model_data/cnn1d_small")
    set(MODEL_NAME "cnn1d")
else()
    # Default: DSCNN_V2_SMALL
    set(MODEL_DATA_DIR "model_data/dscnn_v2_small")
    set(MODEL_NAME "ds_cnn")
endif()

message(STATUS "Model Profiler Model: ${AUTOROE_MODEL_PROFILER_MODEL}")
message(STATUS "Model data directory: ${MODEL_DATA_DIR}")
message(STATUS "Model name: ${MODEL_NAME}")

# Add model_data directory to include path
target_include_directories(${COMPONENT_TARGET} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/${MODEL_DATA_DIR}")

# Build model_data.cc from selected model directory
set(MODEL_DATA_CC "${CMAKE_CURRENT_SOURCE_DIR}/${MODEL_DATA_DIR}/model_data.cc")
if(EXISTS "${MODEL_DATA_CC}")
    target_sources(${COMPONENT_TARGET} PRIVATE "${MODEL_DATA_CC}")
else()
    message(FATAL_ERROR "model_data.cc not found at ${MODEL_DATA_CC}")
endif()