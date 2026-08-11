#pragma once
#include <stdint.h>
#include "autorole_config.h"

constexpr uint8_t kAutoRoleMailboxSchemaVersion = 1U;
constexpr uint16_t kAutoRoleMailboxEmptySenderId = 0xffffU;
constexpr char kAutoRoleMailboxSlotOrder[] = "sender_id_ascending_compact_v1";
constexpr char kAutoRoleMailboxLinkMode[] = "firmware_constant_q7_127";

struct MessageSlot {
  uint16_t sender_id;
  uint16_t seq;
  uint8_t age;
  uint8_t valid;
  int8_t payload[AUTOROLE_MESSAGE_DIM];
};

struct Mailbox {
  MessageSlot slots[AUTOROLE_MAX_NEIGHBORS];
};

void mailbox_init(Mailbox* box);
// Valid slots are compact and ordered by ascending sender_id; invalid slots are zeroed.
void mailbox_canonicalize(Mailbox* box);
void mailbox_tick(Mailbox* box, uint8_t ttl);
// Returns false for malformed input or an equal/stale sequence for an active sender.
bool mailbox_update(Mailbox* box, uint16_t sender_id, uint16_t seq, const int8_t* payload);
uint8_t mailbox_valid_count(const Mailbox* box);
