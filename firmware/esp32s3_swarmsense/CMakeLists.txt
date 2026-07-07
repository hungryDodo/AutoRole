cmake_minimum_required(VERSION 3.5)
include($ENV{IDF_PATH}/tools/cmake/project.cmake)

# Accept role from command line: idf.py -B build_sender -DAUTOROE_NODE_ROLE=SENDER
if(NOT AUTOROE_NODE_ROLE)
    set(AUTOROE_NODE_ROLE "RECEIVER" CACHE STRING "Node role: SENDER or RECEIVER")
endif()
string(TOUPPER "${AUTOROE_NODE_ROLE}" AUTOROE_NODE_ROLE_UPPER)
if(NOT AUTOROE_NODE_ROLE_UPPER STREQUAL "SENDER" AND NOT AUTOROE_NODE_ROLE_UPPER STREQUAL "RECEIVER")
    message(FATAL_ERROR "AUTOROE_NODE_ROLE must be SENDER or RECEIVER, got: ${AUTOROE_NODE_ROLE}")
endif()
# Store in cache so it persists in the build dir
set(AUTOROE_NODE_ROLE "${AUTOROE_NODE_ROLE_UPPER}" CACHE STRING "Node role: SENDER or RECEIVER" FORCE)

# New sweep-friendly flags: AUTOROE_ESPNOW_PAYLOAD_BYTES, AUTOROE_ESPNOW_INTERVAL_MS
# These derive SEND_INTERVAL_MS and PAYLOAD_PAD_BYTES for backward compatibility.
if(DEFINED AUTOROE_ESPNOW_INTERVAL_MS)
    set(SEND_INTERVAL_MS "${AUTOROE_ESPNOW_INTERVAL_MS}" CACHE STRING "Send interval in milliseconds" FORCE)
elseif(NOT SEND_INTERVAL_MS)
    set(SEND_INTERVAL_MS "1000" CACHE STRING "Send interval in milliseconds")
endif()

if(DEFINED AUTOROE_ESPNOW_PAYLOAD_BYTES)
    math(EXPR PAYLOAD_PAD_BYTES "${AUTOROE_ESPNOW_PAYLOAD_BYTES} - 12")
    if(PAYLOAD_PAD_BYTES LESS 0)
        set(PAYLOAD_PAD_BYTES 0)
    endif()
    set(PAYLOAD_PAD_BYTES "${PAYLOAD_PAD_BYTES}" CACHE STRING "Payload padding bytes" FORCE)
elseif(NOT DEFINED PAYLOAD_PAD_BYTES)
    set(PAYLOAD_PAD_BYTES "0" CACHE STRING "Payload padding bytes (total = 12 + PAD)")
endif()

project(swarmsense)