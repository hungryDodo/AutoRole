idf_component_register(
    SRCS "swarmsense_status_led.c"
    INCLUDE_DIRS "include"
    REQUIRES driver led_strip
)
