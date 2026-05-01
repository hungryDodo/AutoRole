set(SRC_FILES "swarmsense_transport_espnow.c")
set(DEPS swarmsense_protocol swarmsense_router esp_wifi nvs_flash esp_event esp_netif)

idf_component_register(
    SRCS ${SRC_FILES}
    INCLUDE_DIRS "include"
    REQUIRES ${DEPS}
)
