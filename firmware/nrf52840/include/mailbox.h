#pragma once
#include <stdint.h>
#include "autorole_config.h"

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
void mailbox_tick(Mailbox* box, uint8_t ttl);
void mailbox_update(Mailbox* box, uint16_t sender_id, uint16_t seq, const int8_t* payload);
uint8_t mailbox_valid_count(const Mailbox* box);
