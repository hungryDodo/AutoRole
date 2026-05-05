idf_component_register(
    SRCS "swarmsense_protocol.c" "swarmsense_cw_gossip.c"
    INCLUDE_DIRS "include"
    REQUIRES swarmsense_router
)