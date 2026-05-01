idf_component_register(
    SRCS "swarmsense_model_profiler.c"
    INCLUDE_DIRS "include"
    REQUIRES log esp_timer
)

if(CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM)
    # Link TFLM and esp-nn libraries when real TFLM path is enabled
    # These come from esp-tflite-micro component
    target_link_libraries(${COMPONENT_LIB} esp-tflite-micro esp-nn)
endif()