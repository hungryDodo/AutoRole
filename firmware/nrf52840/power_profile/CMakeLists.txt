cmake_minimum_required(VERSION 3.20.0)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(autorole_tiny_nrf52840_power_profile)

set(AUTOROLE_PROFILE_POWER 0 CACHE STRING "Build the standalone AutoRole role power profiler")
set(AUTOROLE_POWER_ROLE_SECONDS 30 CACHE STRING "Duration of each profiled role in seconds")
set(AUTOROLE_POWER_FIXED_ROLE -1 CACHE STRING "Fixed power profile role: -1 cycles all roles, 0=SLEEP, 1=SENTINEL, 2=SCOUT, 3=RELAY, 4=REPORTER")
set(AUTOROLE_POWER_UART_MARKERS 1 CACHE STRING
    "Enable UART markers in power profiling firmware")
set(AUTOROLE_POWER_GPIO_MARKERS 0 CACHE STRING
    "Enable one-shot PPK2 markers on Arduino D2 through D9")
set(AUTOROLE_POWER_BATCH_REPEATS 1 CACHE STRING
    "Repeat each marked sensing/mailbox/message/inference operator this many times")
set(AUTOROLE_POWER_CONTINUOUS_TRAJECTORY 0 CACHE STRING
    "Replay the hash-bound continuous-role trajectory and report its digest")
set(AUTOROLE_TRAJECTORY_DIR
    "${CMAKE_CURRENT_LIST_DIR}/../generated/continuous_role_trajectory_v1" CACHE PATH
    "Directory containing trajectory_autorole.h and its exact weights_autorole.h")
set(AUTOROLE_GENERATED_DIR "${CMAKE_CURRENT_LIST_DIR}/../generated" CACHE PATH
    "Directory containing the exported AutoRole header")
if(NOT AUTOROLE_PROFILE_POWER)
  message(FATAL_ERROR
    "This is the standalone power profiling application. "
    "Build with -DAUTOROLE_PROFILE_POWER=1.")
endif()
if(NOT "${AUTOROLE_POWER_BATCH_REPEATS}" MATCHES "^[1-9][0-9]*$")
  message(FATAL_ERROR "AUTOROLE_POWER_BATCH_REPEATS must be a positive integer")
endif()
message(STATUS
  "AutoRole power operator batch: contract=operator_batch_v1 repeats=${AUTOROLE_POWER_BATCH_REPEATS}")

if(AUTOROLE_POWER_CONTINUOUS_TRAJECTORY)
  set(AUTOROLE_GENERATED_DIR "${AUTOROLE_TRAJECTORY_DIR}")
  if(NOT EXISTS "${AUTOROLE_TRAJECTORY_DIR}/trajectory_autorole.h")
    message(FATAL_ERROR "trajectory_autorole.h is missing from ${AUTOROLE_TRAJECTORY_DIR}")
  endif()
endif()

set(AUTOROLE_FIRMWARE_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)

target_sources(app PRIVATE
  ${AUTOROLE_FIRMWARE_ROOT}/src/power_profile.cpp
  ${AUTOROLE_FIRMWARE_ROOT}/src/power_markers.cpp
  ${AUTOROLE_FIRMWARE_ROOT}/src/int8_nn.cpp
  ${AUTOROLE_FIRMWARE_ROOT}/src/runtime_stage_profile.cpp
  ${AUTOROLE_FIRMWARE_ROOT}/src/dense_q7.cpp
  ${AUTOROLE_FIRMWARE_ROOT}/src/mailbox.cpp
  ${AUTOROLE_FIRMWARE_ROOT}/src/roles.cpp
)

if(AUTOROLE_POWER_CONTINUOUS_TRAJECTORY)
  target_sources(app PRIVATE ${AUTOROLE_FIRMWARE_ROOT}/src/trajectory_replay.cpp)
endif()

target_include_directories(app PRIVATE
  ${AUTOROLE_FIRMWARE_ROOT}/include
  ${AUTOROLE_GENERATED_DIR}
)

if(AUTOROLE_POWER_CONTINUOUS_TRAJECTORY)
  target_include_directories(app PRIVATE ${AUTOROLE_TRAJECTORY_DIR})
endif()

# Keep every translation unit on the dimensions declared by the exported model.
# Without these definitions, autorole_config.h defaults can silently disagree
# with weights_autorole.h in the power-profile application.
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
)
set(AUTOROLE_WEIGHTS_HEADER "${AUTOROLE_GENERATED_DIR}/weights_autorole.h")
foreach(dimension IN LISTS AUTOROLE_MODEL_DIMENSIONS)
  file(STRINGS "${AUTOROLE_WEIGHTS_HEADER}" dimension_line
       REGEX "^#define ${dimension} [0-9]+$" LIMIT_COUNT 1)
  if(NOT dimension_line)
    message(FATAL_ERROR "${AUTOROLE_WEIGHTS_HEADER} does not define ${dimension}")
  endif()
  string(REGEX REPLACE "^#define ${dimension} ([0-9]+)$" "\\1"
         dimension_value "${dimension_line}")
  target_compile_definitions(app PRIVATE ${dimension}=${dimension_value})
endforeach()

target_compile_definitions(app PRIVATE
  AUTOROLE_PROFILE_POWER=${AUTOROLE_PROFILE_POWER}
  AUTOROLE_POWER_ROLE_SECONDS=${AUTOROLE_POWER_ROLE_SECONDS}
  AUTOROLE_POWER_FIXED_ROLE=${AUTOROLE_POWER_FIXED_ROLE}
  AUTOROLE_POWER_UART_MARKERS=${AUTOROLE_POWER_UART_MARKERS}
  AUTOROLE_POWER_GPIO_MARKERS=${AUTOROLE_POWER_GPIO_MARKERS}
  AUTOROLE_POWER_BATCH_REPEATS=${AUTOROLE_POWER_BATCH_REPEATS}
  AUTOROLE_POWER_CONTINUOUS_TRAJECTORY=${AUTOROLE_POWER_CONTINUOUS_TRAJECTORY}
  AUTOROLE_DEBUG_LEDS=0
  AUTOROLE_TELEMETRY=0
)
