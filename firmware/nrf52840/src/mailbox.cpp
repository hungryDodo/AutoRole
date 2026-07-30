#include "mailbox.h"
#include <string.h>

void mailbox_init(Mailbox* box) {
  memset(box, 0, sizeof(Mailbox));
  for (int i = 0; i < AUTOROLE_MAX_NEIGHBORS; ++i) {
    box->slots[i].sender_id = 0xFFFF;
  }
}

void mailbox_tick(Mailbox* box, uint8_t ttl) {
  for (int i = 0; i < AUTOROLE_MAX_NEIGHBORS; ++i) {
    if (box->slots[i].valid && box->slots[i].age < 255) box->slots[i].age++;
    if (box->slots[i].age > ttl) box->slots[i].valid = 0;
  }
}

void mailbox_update(Mailbox* box, uint16_t sender_id, uint16_t seq, const int8_t* payload) {
  int slot = -1;
  for (int i = 0; i < AUTOROLE_MAX_NEIGHBORS; ++i) {
    if (box->slots[i].sender_id == sender_id) { slot = i; break; }
    if (slot < 0 && box->slots[i].sender_id == 0xFFFF) slot = i;
  }
  if (slot < 0) slot = 0; // simple replacement; later use link score / age.
  box->slots[slot].sender_id = sender_id;
  box->slots[slot].seq = seq;
  box->slots[slot].age = 0;
  box->slots[slot].valid = 1;
  memcpy(box->slots[slot].payload, payload, AUTOROLE_MESSAGE_DIM);
}

uint8_t mailbox_valid_count(const Mailbox* box) {
  uint8_t count = 0;
  for (int i = 0; i < AUTOROLE_MAX_NEIGHBORS; ++i) {
    if (box->slots[i].valid) count++;
  }
  return count;
}
