#pragma once

#include <stdint.h>

#include <zephyr/kernel.h>

#include "mailbox.h"

// Initializes the bounded AR1 console relay and binds its mailbox/print locks.
bool runtime_usb_relay_init(
    Mailbox* mailbox, k_mutex* state_mutex, k_mutex* telemetry_mutex,
    int node_id);

// Drains complete console lines accumulated by the UART ISR.
void runtime_usb_relay_poll();

// Emits one canonical AR1 TX line for an active message head.
void runtime_usb_relay_print_tx(uint16_t sequence, const int8_t* payload);
