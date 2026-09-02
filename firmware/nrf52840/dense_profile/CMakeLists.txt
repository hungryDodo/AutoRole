cmake_minimum_required(VERSION 3.20.0)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(autorole_nrf52840_dense_profile)

set(AUTOROLE_DENSE_PROFILE 0 CACHE STRING
    "Build the deterministic no-RF dense primitive profiler")
set(AUTOROLE_GENERATED_DIR "${CMAKE_CURRENT_LIST_DIR}/../generated" CACHE PATH
    "Directory containing weights_autorole.h")
set(AUTOROLE_PROFILE_ARTIFACT_LABEL "dense_shape_current_l0" CACHE STRING
    "Short public label for the profiled primitive")
set(AUTOROLE_PROFILE_WARMUP_STEPS 64 CACHE STRING "Untimed warm-up steps")
set(AUTOROLE_PROFILE_SCORED_STEPS 2048 CACHE STRING "Retained timed steps")
set(AUTOROLE_DENSE_PROFILE_LAYER 0 CACHE STRING
    "Message encoder layer to profile: 0 or 2")
set(AUTOROLE_CMSIS_MESSAGE_BATCH 2 CACHE STRING
    "Rows per CMSIS call: 2 or 4")
set(AUTOROLE_CMSIS_OUTPUT_TILE 64 CACHE STRING "CMSIS-NN output tile")

if(NOT AUTOROLE_DENSE_PROFILE)
  message(FATAL_ERROR
    "This is the standalone dense profiler. Build with "
    "-DAUTOROLE_DENSE_PROFILE=1.")
endif()
foreach(value AUTOROLE_PROFILE_WARMUP_STEPS AUTOROLE_PROFILE_SCORED_STEPS
              AUTOROLE_CMSIS_OUTPUT_TILE)
  if(NOT "${${value}}" MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "${value} must be a positive integer")
  endif()
endforeach()
if(AUTOROLE_PROFILE_SCORED_STEPS GREATER 4096)
  message(FATAL_ERROR "AUTOROLE_PROFILE_SCORED_STEPS must not exceed 4096")
endif()
if(NOT AUTOROLE_DENSE_PROFILE_LAYER MATCHES "^(0|2)$")
  message(FATAL_ERROR "AUTOROLE_DENSE_PROFILE_LAYER must be 0 or 2")
endif()
if(NOT AUTOROLE_CMSIS_MESSAGE_BATCH MATCHES "^(2|4)$")
  message(FATAL_ERROR "AUTOROLE_CMSIS_MESSAGE_BATCH must be 2 or 4")
endif()

set(AUTOROLE_FIRMWARE_ROOT "${CMAKE_CURRENT_LIST_DIR}/..")
set(AUTOROLE_WEIGHTS_HEADER "${AUTOROLE_GENERATED_DIR}/weights_autorole.h")
if(NOT EXISTS "${AUTOROLE_WEIGHTS_HEADER}")
  message(FATAL_ERROR "missing ${AUTOROLE_WEIGHTS_HEADER}")
endif()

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
  message(FATAL_ERROR "checkpoint SHA-256 must contain 64 lowercase hex digits")
endif()

target_sources(app PRIVATE
  src/main.cpp
  ${AUTOROLE_FIRMWARE_ROOT}/src/dense_q7.cpp)
target_include_directories(app PRIVATE
  ${AUTOROLE_GENERATED_DIR}
  ${AUTOROLE_FIRMWARE_ROOT}/include)
target_compile_definitions(app PRIVATE
  AUTOROLE_DENSE_PROFILE=${AUTOROLE_DENSE_PROFILE}
  AUTOROLE_PROFILE_ARTIFACT_LABEL="${AUTOROLE_PROFILE_ARTIFACT_LABEL}"
  AUTOROLE_PROFILE_ARTIFACT_SHA256="${checkpoint_sha256}"
  AUTOROLE_PROFILE_WARMUP_STEPS=${AUTOROLE_PROFILE_WARMUP_STEPS}
  AUTOROLE_PROFILE_SCORED_STEPS=${AUTOROLE_PROFILE_SCORED_STEPS}
  AUTOROLE_DENSE_PROFILE_LAYER=${AUTOROLE_DENSE_PROFILE_LAYER}
  AUTOROLE_USE_CMSIS_NN=1
  AUTOROLE_USE_DIRECT_DSP=0
  AUTOROLE_CMSIS_MESSAGE_BATCH=${AUTOROLE_CMSIS_MESSAGE_BATCH}
  AUTOROLE_CMSIS_OUTPUT_TILE=${AUTOROLE_CMSIS_OUTPUT_TILE})
