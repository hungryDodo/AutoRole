#pragma once

#include <stddef.h>
#include <stdint.h>

#include "autorole_config.h"

// The codec is deliberately independent of Zephyr so its binary contract can
// be tested on the host without starting a Bluetooth stack.
constexpr uint8_t kAutoRoleBleMailboxWireVersion = 1U;
constexpr size_t kAutoRoleBleMailboxFrameBytes =
    1U + sizeof(uint16_t) + sizeof(uint16_t) + AUTOROLE_MESSAGE_DIM + 1U;
constexpr size_t kAutoRoleBleManufacturerPrefixBytes = 2U;
constexpr size_t kAutoRoleBleManufacturerPayloadBytes =
    kAutoRoleBleManufacturerPrefixBytes + kAutoRoleBleMailboxFrameBytes;
static_assert(AUTOROLE_MESSAGE_DIM > 0, "BLE mailbox needs a non-empty message");
static_assert(kAutoRoleBleManufacturerPayloadBytes <= 29U,
              "BLE mailbox must fit a legacy advertising payload");

struct BleMailboxPacket {
  uint16_t sender_id;
  uint16_t sequence;
  int8_t payload[AUTOROLE_MESSAGE_DIM];
};

enum class BleMailboxDecodeStatus : uint8_t {
  kAccepted = 0,
  kMalformed,
  kWrongVersion,
  kChecksumMismatch,
  kSelfSent,
};

// CRC-8/ATM over every wire byte except the final checksum byte.
uint8_t ble_mailbox_crc8(const uint8_t* bytes, size_t size);

// Encodes a fixed-size, little-endian wire frame. The reserved mailbox sender
// ID is rejected before mutating the output buffer.
bool ble_mailbox_encode(uint16_t sender_id, uint16_t sequence,
                        const int8_t* payload, uint8_t* frame,
                        size_t frame_size);

// Decodes only an exact-size frame and writes `packet` after every validation
// check passes. `local_sender_id` prevents a node from delivering its own BLE
// advertisement to the mailbox.
BleMailboxDecodeStatus ble_mailbox_decode(const uint8_t* frame,
                                          size_t frame_size,
                                          uint16_t local_sender_id,
                                          BleMailboxPacket* packet);
