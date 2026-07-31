cmake_minimum_required(VERSION 3.20.0)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(autorole_tiny_nrf52840_power_profile)

set(AUTOROLE_PROFILE_POWER 0 CACHE STRING "Build the standalone AutoRole role power profiler")
set(AUTOROLE_POWER_ROLE_SECONDS 30 CACHE STRING "Duration of each profiled role in seconds")
set(AUTOROLE_POWER_FIXED_ROLE -1 CACHE STRING "Fixed power profile role: -1 cycles all roles, 0=SLEEP, 1=SENTINEL, 2=SCOUT, 3=RELAY, 4=REPORTER")
set(AUTOROLE_POWER_UART_MARKERS 1 CACHE STRING
    "Enable UART markers in power profiling firmware")
if(NOT AUTOROLE_PROFILE_POWER)
  message(FATAL_ERROR
    "This is the standalone power profiling application. "
    "Build with -DAUTOROLE_PROFILE_POWER=1.")
endif()

set(AUTOROLE_FIRMWARE_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)

target_sources(app PRIVATE
  ${AUTOROLE_FIRMWARE_ROOT}/src/power_profile.cpp
  ${AUTOROLE_FIRMWARE_ROOT}/src/int8_nn.cpp
  ${AUTOROLE_FIRMWARE_ROOT}/src/dense_q7.cpp
  ${AUTOROLE_FIRMWARE_ROOT}/src/mailbox.cpp
  ${AUTOROLE_FIRMWARE_ROOT}/src/roles.cpp
)

target_include_directories(app PRIVATE
  ${AUTOROLE_FIRMWARE_ROOT}/include
  ${AUTOROLE_FIRMWARE_ROOT}/generated
)

target_compile_definitions(app PRIVATE
  AUTOROLE_PROFILE_POWER=${AUTOROLE_PROFILE_POWER}
  AUTOROLE_POWER_ROLE_SECONDS=${AUTOROLE_POWER_ROLE_SECONDS}
  AUTOROLE_POWER_FIXED_ROLE=${AUTOROLE_POWER_FIXED_ROLE}
  AUTOROLE_POWER_UART_MARKERS=${AUTOROLE_POWER_UART_MARKERS}
  AUTOROLE_DEBUG_LEDS=0
  AUTOROLE_TELEMETRY=0
)
