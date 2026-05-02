idf_component_register(
    SRCS "autorole_model_store.c"
    INCLUDE_DIRS "include"
    REQUIRES
        esp_partition
        fatfs
        nvs_flash
)
