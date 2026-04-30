idf_component_register(
    SRCS "app_main.c"
    INCLUDE_DIRS ""
    REQUIRES swarmsense_router swarmsense_protocol swarmsense_model swarmsense_transport
)