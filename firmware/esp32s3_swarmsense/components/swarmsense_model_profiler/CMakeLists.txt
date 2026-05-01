idf_component_register(
    SRCS "swarmsense_model_profiler.cpp" "model_data/model_data.cc"
    INCLUDE_DIRS "include" "model_data"
    REQUIRES
        esp_timer
        heap
        freertos
        esp-tflite-micro
)
