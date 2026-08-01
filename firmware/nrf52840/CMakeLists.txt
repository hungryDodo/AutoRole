cmake_minimum_required(VERSION 3.20.0)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(autorole_tiny_nrf52840)

set(AUTOROLE_NODE_ID 0 CACHE STRING "Compile-time AutoRole node identifier")
set(AUTOROLE_DEBUG_LEDS 1 CACHE STRING "Enable debug LED behavior")
set(AUTOROLE_IDENTIFY_LEDS 0 CACHE STRING "Hold a node-specific LED identity marker")
set(AUTOROLE_TELEMETRY 0 CACHE STRING "Enable runtime telemetry printk output")
set(AUTOROLE_USB_RELAY 1 CACHE STRING "Enable the bounded AR1 UART relay protocol")
set(AUTOROLE_BASE_PERIOD_MS 250 CACHE STRING "Base scheduler period; hardware smoke builds may shorten it")
set(AUTOROLE_GENERATED_DIR "${CMAKE_CURRENT_SOURCE_DIR}/generated" CACHE PATH "Directory containing weights_autorole.h")
set(AUTOROLE_SENSOR_DIM 2 CACHE STRING "Sensor input dimensions")
set(AUTOROLE_HIDDEN_DIM 16 CACHE STRING "Recurrent hidden dimensions")
set(AUTOROLE_MESSAGE_DIM 8 CACHE STRING "Message dimensions")
set(AUTOROLE_TASK_DIM 2 CACHE STRING "Task output dimensions")
set(AUTOROLE_META_DIM 4 CACHE STRING "Mailbox metadata dimensions")
set(AUTOROLE_SENSOR_EMBED_DIM 16 CACHE STRING "Sensor encoder width")
set(AUTOROLE_MSG_EMBED_DIM 16 CACHE STRING "Message encoder width")
set(AUTOROLE_STATE_DEPTH 2 CACHE STRING "State-update dense depth (2 through 4)")
set(AUTOROLE_ROLE_COUNT 5 CACHE STRING "Role latent dimensions")
set(AUTOROLE_MAX_NEIGHBORS 6 CACHE STRING "Mailbox slot count")
set(AUTOROLE_INFERENCE_STACK_BYTES 1536 CACHE STRING "Inference thread stack reservation")
set(AUTOROLE_INFERENCE_STRIDE 1 CACHE STRING "Multiply the role-controlled inference cadence")
set(AUTOROLE_USE_CMSIS_NN 0 CACHE STRING "Use CMSIS-NN DSP matrix accumulation")
set(AUTOROLE_CMSIS_OUTPUT_TILE 64 CACHE STRING "CMSIS-NN output rows per int32 scratch tile")
set(AUTOROLE_CMSIS_MESSAGE_BATCH 1 CACHE STRING "Message rows sharing one CMSIS-NN weight traversal")
set(AUTOROLE_USE_DIRECT_DSP 0 CACHE STRING "Use direct Cortex-M4 SMLAD Q7 dot products")
set(AUTOROLE_OTA_SMP 0 CACHE STRING "Enable the non-production BLE MCUmgr/SMP startup prototype")

# Application CMake options need an explicit lookup when this is a sysbuild
# image; otherwise top-level -D values remain in the sysbuild cache.
foreach(option
    AUTOROLE_NODE_ID
    AUTOROLE_DEBUG_LEDS
    AUTOROLE_IDENTIFY_LEDS
    AUTOROLE_TELEMETRY
    AUTOROLE_USB_RELAY
    AUTOROLE_BASE_PERIOD_MS
    AUTOROLE_GENERATED_DIR
    AUTOROLE_SENSOR_DIM
    AUTOROLE_HIDDEN_DIM
    AUTOROLE_MESSAGE_DIM
    AUTOROLE_TASK_DIM
    AUTOROLE_META_DIM
    AUTOROLE_SENSOR_EMBED_DIM
    AUTOROLE_MSG_EMBED_DIM
    AUTOROLE_STATE_DEPTH
    AUTOROLE_ROLE_COUNT
    AUTOROLE_MAX_NEIGHBORS
    AUTOROLE_INFERENCE_STACK_BYTES
    AUTOROLE_INFERENCE_STRIDE
    AUTOROLE_USE_CMSIS_NN
    AUTOROLE_CMSIS_OUTPUT_TILE
    AUTOROLE_CMSIS_MESSAGE_BATCH
    AUTOROLE_USE_DIRECT_DSP
    AUTOROLE_OTA_SMP)
  zephyr_get(${option})
endforeach()

if(NOT AUTOROLE_OTA_SMP MATCHES "^[01]$")
  message(FATAL_ERROR "AUTOROLE_OTA_SMP must be 0 or 1")
endif()

if(AUTOROLE_OTA_SMP)
  if(NOT CONFIG_BOOTLOADER_MCUBOOT OR
     NOT CONFIG_MCUMGR_TRANSPORT_BT OR
     NOT CONFIG_MCUMGR_GRP_IMG)
    message(FATAL_ERROR
      "AUTOROLE_OTA_SMP=1 requires prj_ota.conf with MCUboot, BLE SMP, and image management")
  endif()
  target_sources(app PRIVATE src/ota_smp.cpp)
endif()

target_sources(app PRIVATE
  src/main.cpp
  src/int8_nn.cpp
  src/dense_q7.cpp
  src/mailbox.cpp
  src/roles.cpp
  src/debug.cpp
)

target_include_directories(app PRIVATE include "${AUTOROLE_GENERATED_DIR}")
target_compile_definitions(app PRIVATE
  AUTOROLE_NODE_ID=${AUTOROLE_NODE_ID}
  AUTOROLE_DEBUG_LEDS=${AUTOROLE_DEBUG_LEDS}
  AUTOROLE_IDENTIFY_LEDS=${AUTOROLE_IDENTIFY_LEDS}
  AUTOROLE_TELEMETRY=${AUTOROLE_TELEMETRY}
  AUTOROLE_USB_RELAY=${AUTOROLE_USB_RELAY}
  AUTOROLE_BASE_PERIOD_MS=${AUTOROLE_BASE_PERIOD_MS}
  AUTOROLE_SENSOR_DIM=${AUTOROLE_SENSOR_DIM}
  AUTOROLE_HIDDEN_DIM=${AUTOROLE_HIDDEN_DIM}
  AUTOROLE_MESSAGE_DIM=${AUTOROLE_MESSAGE_DIM}
  AUTOROLE_TASK_DIM=${AUTOROLE_TASK_DIM}
  AUTOROLE_META_DIM=${AUTOROLE_META_DIM}
  AUTOROLE_SENSOR_EMBED_DIM=${AUTOROLE_SENSOR_EMBED_DIM}
  AUTOROLE_MSG_EMBED_DIM=${AUTOROLE_MSG_EMBED_DIM}
  AUTOROLE_STATE_DEPTH=${AUTOROLE_STATE_DEPTH}
  AUTOROLE_ROLE_COUNT=${AUTOROLE_ROLE_COUNT}
  AUTOROLE_MAX_NEIGHBORS=${AUTOROLE_MAX_NEIGHBORS}
  AUTOROLE_INFERENCE_STACK_BYTES=${AUTOROLE_INFERENCE_STACK_BYTES}
  AUTOROLE_INFERENCE_STRIDE=${AUTOROLE_INFERENCE_STRIDE}
  AUTOROLE_USE_CMSIS_NN=${AUTOROLE_USE_CMSIS_NN}
  AUTOROLE_CMSIS_OUTPUT_TILE=${AUTOROLE_CMSIS_OUTPUT_TILE}
  AUTOROLE_CMSIS_MESSAGE_BATCH=${AUTOROLE_CMSIS_MESSAGE_BATCH}
  AUTOROLE_USE_DIRECT_DSP=${AUTOROLE_USE_DIRECT_DSP}
  AUTOROLE_OTA_SMP=${AUTOROLE_OTA_SMP}
)

# Emit per-function static stack estimates next to application objects.  These
# complement (but do not replace) the runtime high-water telemetry.
target_compile_options(app PRIVATE -fstack-usage)
