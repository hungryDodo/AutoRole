cmake_minimum_required(VERSION 3.20.0)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(autorole_nrf52840_runtime_profile)

set(AUTOROLE_RUNTIME_PROFILE 0 CACHE STRING
    "Build the deterministic no-RF AutoRole runtime profiler")
set(AUTOROLE_GENERATED_DIR "${CMAKE_CURRENT_LIST_DIR}/../generated" CACHE PATH
    "Directory containing weights_autorole.h")
set(AUTOROLE_PROFILE_ARTIFACT_LABEL "tracked_q7" CACHE STRING
    "Short public label for the profiled trained artifact")
set(AUTOROLE_PROFILE_WARMUP_STEPS 64 CACHE STRING "Untimed warm-up steps")
set(AUTOROLE_PROFILE_SCORED_STEPS 2048 CACHE STRING "Retained timed steps")
set(AUTOROLE_PROFILE_NEIGHBORS 6 CACHE STRING "Valid mailbox rows per step")
set(AUTOROLE_USE_CMSIS_NN 0 CACHE STRING "Use tiled CMSIS-NN accumulation")
set(AUTOROLE_CMSIS_OUTPUT_TILE 16 CACHE STRING "CMSIS-NN output tile")
set(AUTOROLE_CMSIS_MESSAGE_BATCH 1 CACHE STRING "Message rows per CMSIS call")
set(AUTOROLE_RUNTIME_PROFILE_ONE_LAYER_MAP_REDUCE 0 CACHE STRING
    "Profile a one-layer ReLU map with mean/sum reduction")
set(AUTOROLE_RUNTIME_STAGE_PROFILE 0 CACHE STRING
    "Record profile-only in-context mailbox stage cycles")
set(AUTOROLE_USE_DIRECT_DSP 0 CACHE STRING "Use direct Cortex-M4 SMLAD dots")

if(NOT AUTOROLE_RUNTIME_PROFILE)
  message(FATAL_ERROR
    "This is the standalone runtime profiler. Build with "
    "-DAUTOROLE_RUNTIME_PROFILE=1.")
endif()
if(AUTOROLE_USE_CMSIS_NN AND AUTOROLE_USE_DIRECT_DSP)
  message(FATAL_ERROR "CMSIS-NN and direct DSP are mutually exclusive")
endif()
foreach(value AUTOROLE_PROFILE_WARMUP_STEPS AUTOROLE_PROFILE_SCORED_STEPS
              AUTOROLE_PROFILE_NEIGHBORS AUTOROLE_CMSIS_OUTPUT_TILE
              AUTOROLE_CMSIS_MESSAGE_BATCH)
  if(NOT "${${value}}" MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "${value} must be a positive integer")
  endif()
endforeach()
if(AUTOROLE_PROFILE_SCORED_STEPS GREATER 4096)
  message(FATAL_ERROR "AUTOROLE_PROFILE_SCORED_STEPS must not exceed 4096")
endif()
if(NOT AUTOROLE_RUNTIME_PROFILE_ONE_LAYER_MAP_REDUCE MATCHES "^[01]$")
  message(FATAL_ERROR
    "AUTOROLE_RUNTIME_PROFILE_ONE_LAYER_MAP_REDUCE must be zero or one")
endif()
if(NOT AUTOROLE_RUNTIME_STAGE_PROFILE MATCHES "^[01]$")
  message(FATAL_ERROR "AUTOROLE_RUNTIME_STAGE_PROFILE must be zero or one")
endif()

set(AUTOROLE_FIRMWARE_ROOT "${CMAKE_CURRENT_LIST_DIR}/..")
set(AUTOROLE_WEIGHTS_HEADER "${AUTOROLE_GENERATED_DIR}/weights_autorole.h")
if(NOT EXISTS "${AUTOROLE_WEIGHTS_HEADER}")
  message(FATAL_ERROR "missing ${AUTOROLE_WEIGHTS_HEADER}")
endif()

set(AUTOROLE_MODEL_DIMENSIONS
  AUTOROLE_SENSOR_DIM
  AUTOROLE_HIDDEN_DIM
  AUTOROLE_MESSAGE_DIM
  AUTOROLE_TASK_DIM
  AUTOROLE_META_DIM
  AUTOROLE_SENSOR_EMBED_DIM
  AUTOROLE_MSG_EMBED_DIM
  AUTOROLE_STATE_DEPTH
  AUTOROLE_ROLE_COUNT
  AUTOROLE_MAX_NEIGHBORS)
foreach(dimension IN LISTS AUTOROLE_MODEL_DIMENSIONS)
  file(STRINGS "${AUTOROLE_WEIGHTS_HEADER}" dimension_line
       REGEX "^#define ${dimension} [0-9]+$" LIMIT_COUNT 1)
  if(NOT dimension_line)
    message(FATAL_ERROR "${AUTOROLE_WEIGHTS_HEADER} does not define ${dimension}")
  endif()
  string(REGEX REPLACE "^#define ${dimension} ([0-9]+)$" "\\1"
         dimension_value "${dimension_line}")
  target_compile_definitions(app PRIVATE ${dimension}=${dimension_value})
  if(dimension STREQUAL "AUTOROLE_MAX_NEIGHBORS" AND
     AUTOROLE_PROFILE_NEIGHBORS GREATER dimension_value)
    message(FATAL_ERROR "profile neighbors exceed exported mailbox capacity")
  endif()
endforeach()

file(STRINGS "${AUTOROLE_WEIGHTS_HEADER}" checkpoint_line
     REGEX "^#define AUTOROLE_EXPORT_CHECKPOINT_SHA256 \"[0-9a-f]+\"$"
     LIMIT_COUNT 1)
if(NOT checkpoint_line)
  message(FATAL_ERROR "weights header lacks a canonical checkpoint SHA-256")
endif()
string(REGEX REPLACE
       "^#define AUTOROLE_EXPORT_CHECKPOINT_SHA256 \"([0-9a-f]+)\"$" "\\1"
       checkpoint_sha256 "${checkpoint_line}")
string(LENGTH "${checkpoint_sha256}" checkpoint_sha256_length)
if(NOT checkpoint_sha256_length EQUAL 64)
  message(FATAL_ERROR "checkpoint SHA-256 must contain exactly 64 lowercase hex digits")
endif()

target_sources(app PRIVATE
  src/main.cpp
  ${AUTOROLE_FIRMWARE_ROOT}/src/int8_nn.cpp
  ${AUTOROLE_FIRMWARE_ROOT}/src/runtime_stage_profile.cpp
  ${AUTOROLE_FIRMWARE_ROOT}/src/dense_q7.cpp
  ${AUTOROLE_FIRMWARE_ROOT}/src/mailbox.cpp
  ${AUTOROLE_FIRMWARE_ROOT}/src/roles.cpp)
target_include_directories(app PRIVATE
  ${AUTOROLE_FIRMWARE_ROOT}/include
  ${AUTOROLE_GENERATED_DIR})
target_compile_definitions(app PRIVATE
  AUTOROLE_RUNTIME_PROFILE=${AUTOROLE_RUNTIME_PROFILE}
  AUTOROLE_PROFILE_ARTIFACT_LABEL="${AUTOROLE_PROFILE_ARTIFACT_LABEL}"
  AUTOROLE_PROFILE_ARTIFACT_SHA256="${checkpoint_sha256}"
  AUTOROLE_PROFILE_WARMUP_STEPS=${AUTOROLE_PROFILE_WARMUP_STEPS}
  AUTOROLE_PROFILE_SCORED_STEPS=${AUTOROLE_PROFILE_SCORED_STEPS}
  AUTOROLE_PROFILE_NEIGHBORS=${AUTOROLE_PROFILE_NEIGHBORS}
  AUTOROLE_USE_CMSIS_NN=${AUTOROLE_USE_CMSIS_NN}
  AUTOROLE_CMSIS_OUTPUT_TILE=${AUTOROLE_CMSIS_OUTPUT_TILE}
  AUTOROLE_CMSIS_MESSAGE_BATCH=${AUTOROLE_CMSIS_MESSAGE_BATCH}
  AUTOROLE_RUNTIME_PROFILE_ONE_LAYER_MAP_REDUCE=${AUTOROLE_RUNTIME_PROFILE_ONE_LAYER_MAP_REDUCE}
  AUTOROLE_RUNTIME_STAGE_PROFILE=${AUTOROLE_RUNTIME_STAGE_PROFILE}
  AUTOROLE_USE_DIRECT_DSP=${AUTOROLE_USE_DIRECT_DSP}
  AUTOROLE_DEBUG_LEDS=0
  AUTOROLE_TELEMETRY=0)
