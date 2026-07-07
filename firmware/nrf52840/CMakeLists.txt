cmake_minimum_required(VERSION 3.20.0)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(autorole_tiny_nrf52840)

set(AUTOROLE_NODE_ID 0 CACHE STRING "Compile-time AutoRole node identifier")
set(AUTOROLE_DEBUG_LEDS 1 CACHE STRING "Enable debug LED behavior")
set(AUTOROLE_TELEMETRY 0 CACHE STRING "Enable runtime telemetry printk output")

target_sources(app PRIVATE
  src/main.cpp
  src/int8_nn.cpp
  src/mailbox.cpp
  src/roles.cpp
  src/debug.cpp
)

target_include_directories(app PRIVATE include generated)
target_compile_definitions(app PRIVATE
  AUTOROLE_NODE_ID=${AUTOROLE_NODE_ID}
  AUTOROLE_DEBUG_LEDS=${AUTOROLE_DEBUG_LEDS}
  AUTOROLE_TELEMETRY=${AUTOROLE_TELEMETRY}
)
