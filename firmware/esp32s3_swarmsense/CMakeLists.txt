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

if(NOT SEND_INTERVAL_MS)
    set(SEND_INTERVAL_MS "1000" CACHE STRING "Send interval in milliseconds")
endif()

if(NOT DEFINED PAYLOAD_PAD_BYTES)
    set(PAYLOAD_PAD_BYTES "0" CACHE STRING "Payload padding bytes (total = 12 + PAD)")
endif()

project(swarmsense)