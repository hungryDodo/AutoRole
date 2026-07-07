idf_component_register(
    SRCS "app_main.c"
    INCLUDE_DIRS ""
    REQUIRES swarmsense_router swarmsense_protocol swarmsense_model swarmsense_transport swarmsense_status_led swarmsense_model_profiler swarmsense_sensor_input swarmsense_power_mode esp_timer
)

if(NOT PAYLOAD_PAD_BYTES)
    set(PAYLOAD_PAD_BYTES "0" CACHE STRING "Payload padding bytes")
endif()

target_compile_options(${COMPONENT_LIB} PRIVATE
    -DAUTOROE_ROLE_${AUTOROE_NODE_ROLE}
    -DSEND_INTERVAL_MS=${SEND_INTERVAL_MS}
    -DPAYLOAD_PAD_BYTES=${PAYLOAD_PAD_BYTES}
)