#pragma once

#include <stdint.h>

#include "ble_mailbox_codec.h"

using BleMailboxReceiveCallback = void (*)(const BleMailboxPacket* packet,
                                           void* context);

constexpr uint16_t kBleMailboxAdvertisingIntervalMs = 30U;

// Initializes a non-connectable BLE broadcaster/observer. Received packets
// are queued and delivered only when ble_mailbox_transport_poll() is called.
int ble_mailbox_transport_start(uint16_t local_sender_id,
                                BleMailboxReceiveCallback receive_callback,
                                void* receive_context);

// Replaces the current advertising payload once; it neither acknowledges nor
// retries a message. The sender ID must be the local sender passed at startup.
int ble_mailbox_transport_publish(uint16_t sender_id, uint16_t sequence,
                                  const int8_t* payload);

struct BleMailboxTransportStats {
  uint32_t received_frames_queued;
  uint32_t receive_queue_drops;
  uint32_t closed_callback_drops;
  uint32_t packets_delivered;
};

struct BleMailboxWindowResult {
  int receive_start_error;
  int receive_stop_error;
  int transmit_start_error;
  int transmit_stop_error;
  uint32_t elapsed_ms;
};

// Opens only the requested scan/advertise windows, polls the bounded receive
// queue while either is active, and explicitly stops each at its deadline.
BleMailboxWindowResult ble_mailbox_transport_run_window(
    uint16_t sender_id, uint16_t sequence, const int8_t* payload,
    uint16_t receive_window_ms, uint16_t transmit_window_ms,
    uint16_t poll_interval_ms);

// Runs the registered receive callback for queued, already-decoded packets and
// returns the number delivered during this call.
uint32_t ble_mailbox_transport_poll();

BleMailboxTransportStats ble_mailbox_transport_stats();
