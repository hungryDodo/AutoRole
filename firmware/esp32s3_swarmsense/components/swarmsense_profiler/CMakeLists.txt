idf_component_register(
    SRCS "swarmsense_profiler.c"
    INCLUDE_DIRS "include"
    REQUIRES log esp_timer esp_driver_gpio
)