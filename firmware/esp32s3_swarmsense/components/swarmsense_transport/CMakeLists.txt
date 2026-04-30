idf_component_register(
    SRCS "swarmsense_transport.c"
    INCLUDE_DIRS "include"
    REQUIRES swarmsense_protocol swarmsense_router
)