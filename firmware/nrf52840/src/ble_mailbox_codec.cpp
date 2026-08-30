#include "ble_mailbox_codec.h"

#include <string.h>

#include "mailbox.h"

namespace {

constexpr size_t kVersionOffset = 0U;
constexpr size_t kSenderOffset = kVersionOffset + 1U;
constexpr size_t kSequenceOffset = kSenderOffset + sizeof(uint16_t);
constexpr size_t kPayloadOffset = kSequenceOffset + sizeof(uint16_t);
constexpr size_t kChecksumOffset = kPayloadOffset + AUTOROLE_MESSAGE_DIM;

uint16_t load_le16(const uint8_t* bytes) {
  return static_cast<uint16_t>(bytes[0]) |
         static_cast<uint16_t>(static_cast<uint16_t>(bytes[1]) << 8U);
}

void store_le16(uint8_t* bytes, uint16_t value) {
  bytes[0] = static_cast<uint8_t>(value & 0xffU);
  bytes[1] = static_cast<uint8_t>(value >> 8U);
}

}  // namespace

uint8_t ble_mailbox_crc8(const uint8_t* bytes, size_t size) {
  if (bytes == nullptr) return 0U;
  uint8_t crc = 0U;
  for (size_t index = 0; index < size; ++index) {
    crc ^= bytes[index];
    for (uint8_t bit = 0U; bit < 8U; ++bit) {
      crc = (crc & 0x80U) != 0U ? static_cast<uint8_t>((crc << 1U) ^ 0x07U)
                                : static_cast<uint8_t>(crc << 1U);
    }
  }
  return crc;
}

bool ble_mailbox_encode(uint16_t sender_id, uint16_t sequence,
                        const int8_t* payload, uint8_t* frame,
                        size_t frame_size) {
  if (payload == nullptr || frame == nullptr ||
      frame_size != kAutoRoleBleMailboxFrameBytes ||
      sender_id == kAutoRoleMailboxEmptySenderId) {
    return false;
  }
  uint8_t encoded[kAutoRoleBleMailboxFrameBytes] = {};
  encoded[kVersionOffset] = kAutoRoleBleMailboxWireVersion;
  store_le16(encoded + kSenderOffset, sender_id);
  store_le16(encoded + kSequenceOffset, sequence);
  memcpy(encoded + kPayloadOffset, payload, AUTOROLE_MESSAGE_DIM);
  encoded[kChecksumOffset] = ble_mailbox_crc8(encoded, kChecksumOffset);
  memcpy(frame, encoded, sizeof(encoded));
  return true;
}

BleMailboxDecodeStatus ble_mailbox_decode(const uint8_t* frame,
                                          size_t frame_size,
                                          uint16_t local_sender_id,
                                          BleMailboxPacket* packet) {
  if (frame == nullptr || packet == nullptr ||
      frame_size != kAutoRoleBleMailboxFrameBytes) {
    return BleMailboxDecodeStatus::kMalformed;
  }
  if (frame[kVersionOffset] != kAutoRoleBleMailboxWireVersion) {
    return BleMailboxDecodeStatus::kWrongVersion;
  }
  if (ble_mailbox_crc8(frame, kChecksumOffset) != frame[kChecksumOffset]) {
    return BleMailboxDecodeStatus::kChecksumMismatch;
  }
  const uint16_t sender_id = load_le16(frame + kSenderOffset);
  if (sender_id == kAutoRoleMailboxEmptySenderId) {
    return BleMailboxDecodeStatus::kMalformed;
  }
  if (sender_id == local_sender_id) {
    return BleMailboxDecodeStatus::kSelfSent;
  }
  BleMailboxPacket decoded = {
      sender_id,
      load_le16(frame + kSequenceOffset),
      {},
  };
  memcpy(decoded.payload, frame + kPayloadOffset, AUTOROLE_MESSAGE_DIM);
  *packet = decoded;
  return BleMailboxDecodeStatus::kAccepted;
}
