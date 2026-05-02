idf_component_register(
    SRCS "swarmsense_transport_udp_stub.c"
    INCLUDE_DIRS "include"
    REQUIRES esp_netif esp_wifi nvs_flash
)