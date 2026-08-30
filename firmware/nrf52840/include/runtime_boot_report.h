#pragma once

#include <stdint.h>

void runtime_print_boot_report(
    int node_id, bool sensor_source_ready, int direct_radio_start_error,
    bool relay_ready);
