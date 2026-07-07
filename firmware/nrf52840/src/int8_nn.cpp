#include "int8_nn.h"
#include "weights_autorole.h"
#include <string.h>

static int8_t clamp_s8(int32_t x) {
  if (x > 127) return 127;
  if (x < -128) return -128;
  return static_cast<int8_t>(x);
}

static void relu_s8(int8_t* x, int n) {
  for (int i = 0; i < n; ++i) if (x[i] < 0) x[i] = 0;
}

void autorole_init(AutoRoleState* st) {
  memset(st, 0, sizeof(AutoRoleState));
  st->role = Role::SENTINEL;
}

void autorole_step(AutoRoleState* st, const int8_t* sensor, const uint8_t* sensor_mask, const Mailbox* mailbox) {
  // Placeholder implementation. The exported header contains all quantized arrays;
  // the first hardware milestone wires one small FC layer at a time and checks
  // fixed-point parity against Python tests.
  int32_t evidence = 0;
  for (int i = 0; i < AUTOROLE_SENSOR_DIM; ++i) evidence += sensor[i] * static_cast<int32_t>(sensor_mask[i]);
  for (int s = 0; s < AUTOROLE_MAX_NEIGHBORS; ++s) {
    if (!mailbox->slots[s].valid) continue;
    for (int d = 0; d < AUTOROLE_MESSAGE_DIM; ++d) evidence += mailbox->slots[s].payload[d] / 8;
  }
  st->task_logits[0] = clamp_s8(-evidence / 4);
  st->task_logits[1] = clamp_s8(evidence / 4);
  if (evidence > 40) st->role = Role::SCOUT;
  else if (evidence > 10) st->role = Role::REPORTER;
  else st->role = Role::SENTINEL;
  for (int d = 0; d < AUTOROLE_MESSAGE_DIM; ++d) st->outgoing[d] = clamp_s8(evidence / 8 + d);
}
