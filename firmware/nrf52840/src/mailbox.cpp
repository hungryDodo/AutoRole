#include "mailbox.h"
#include <string.h>

namespace {

void clear_slot(MessageSlot* slot) {
  memset(slot, 0, sizeof(MessageSlot));
  slot->sender_id = kAutoRoleMailboxEmptySenderId;
}

bool sequence_is_newer(uint16_t candidate, uint16_t current) {
  const uint16_t delta = static_cast<uint16_t>(candidate - current);
  return delta != 0U && delta < 0x8000U;
}

}  // namespace

void mailbox_init(Mailbox* box) {
  memset(box, 0, sizeof(Mailbox));
  for (int i = 0; i < AUTOROLE_MAX_NEIGHBORS; ++i) {
    box->slots[i].sender_id = kAutoRoleMailboxEmptySenderId;
  }
}

void mailbox_canonicalize(Mailbox* box) {
  int next = 0;
  for (int index = 0; index < AUTOROLE_MAX_NEIGHBORS; ++index) {
    if (!box->slots[index].valid) continue;
    if (next != index) box->slots[next] = box->slots[index];
    ++next;
  }
  for (int index = next; index < AUTOROLE_MAX_NEIGHBORS; ++index) {
    clear_slot(&box->slots[index]);
  }
  for (int index = 1; index < next; ++index) {
    const MessageSlot candidate = box->slots[index];
    int destination = index;
    while (destination > 0 &&
           box->slots[destination - 1].sender_id > candidate.sender_id) {
      box->slots[destination] = box->slots[destination - 1];
      --destination;
    }
    box->slots[destination] = candidate;
  }
}

void mailbox_tick(Mailbox* box, uint8_t ttl) {
  for (int i = 0; i < AUTOROLE_MAX_NEIGHBORS; ++i) {
    if (box->slots[i].valid && box->slots[i].age < 255) box->slots[i].age++;
    if (box->slots[i].age > ttl) box->slots[i].valid = 0;
  }
  mailbox_canonicalize(box);
}

bool mailbox_update(Mailbox* box, uint16_t sender_id, uint16_t seq, const int8_t* payload) {
  if (box == nullptr || payload == nullptr || sender_id == kAutoRoleMailboxEmptySenderId) {
    return false;
  }
  mailbox_canonicalize(box);
  int slot = -1;
  for (int i = 0; i < AUTOROLE_MAX_NEIGHBORS; ++i) {
    if (box->slots[i].sender_id == sender_id) { slot = i; break; }
    if (slot < 0 && !box->slots[i].valid) slot = i;
  }
  if (slot >= 0 && box->slots[slot].valid &&
      !sequence_is_newer(seq, box->slots[slot].seq)) {
    return false;
  }
  if (slot < 0) {
    slot = 0;
    for (int i = 1; i < AUTOROLE_MAX_NEIGHBORS; ++i) {
      if (box->slots[i].age > box->slots[slot].age) slot = i;
    }
  }
  box->slots[slot].sender_id = sender_id;
  box->slots[slot].seq = seq;
  box->slots[slot].age = 0;
  box->slots[slot].valid = 1;
  memcpy(box->slots[slot].payload, payload, AUTOROLE_MESSAGE_DIM);
  mailbox_canonicalize(box);
  return true;
}

uint8_t mailbox_valid_count(const Mailbox* box) {
  uint8_t count = 0;
  for (int i = 0; i < AUTOROLE_MAX_NEIGHBORS; ++i) {
    if (box->slots[i].valid) count++;
  }
  return count;
}
