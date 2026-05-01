idf_component_register(
    SRCS "swarmsense_model_profiler_stub.c"
    INCLUDE_DIRS "include"
    REQUIRES log
)
# Note: TFLM/ESP-NN dependencies will be added in Phase 4.1
# Currently a stub only — does not require tf-lite-micro to build