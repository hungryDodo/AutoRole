idf_component_register(
    SRCS "swarmsense_memory_policy.c"
    INCLUDE_DIRS "include"
    REQUIRES log esp_timer esp_driver_gpio
)