idf_component_register(
    SRCS "swarmsense_sensor_input.c"
    INCLUDE_DIRS "include"
    REQUIRES esp_driver_uart esp_timer
)