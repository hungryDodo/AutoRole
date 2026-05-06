idf_component_register(
    SRCS "swarmsense_transport_udp_stub.c"
         "swarmsense_udp_replay.c"
    INCLUDE_DIRS "include"
    REQUIRES esp_netif esp_wifi nvs_flash swarmsense_sensor_input
)