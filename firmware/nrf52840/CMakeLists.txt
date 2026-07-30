cmake_minimum_required(VERSION 3.20.0)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(autorole_tiny_nrf52840)

set(AUTOROLE_NODE_ID 0 CACHE STRING "Compile-time AutoRole node identifier")
set(AUTOROLE_DEBUG_LEDS 1 CACHE STRING "Enable debug LED behavior")
set(AUTOROLE_TELEMETRY 0 CACHE STRING "Enable runtime telemetry printk output")
set(AUTOROLE_USB_RELAY 1 CACHE STRING "Enable the bounded AR1 UART relay protocol")
set(AUTOROLE_BASE_PERIOD_MS 250 CACHE STRING "Base scheduler period; hardware smoke builds may shorten it")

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
  AUTOROLE_USB_RELAY=${AUTOROLE_USB_RELAY}
  AUTOROLE_BASE_PERIOD_MS=${AUTOROLE_BASE_PERIOD_MS}
)

# Emit per-function static stack estimates next to application objects.  These
# complement (but do not replace) the runtime high-water telemetry.
target_compile_options(app PRIVATE -fstack-usage)
