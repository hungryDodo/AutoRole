#pragma once
#include <stdint.h>
#include "autorole_config.h"
#include "mailbox.h"
#include "roles.h"

struct AutoRoleState {
  int8_t hidden[AUTOROLE_HIDDEN_DIM];
  int8_t role_latent[AUTOROLE_ROLE_COUNT];
  int8_t outgoing[AUTOROLE_MESSAGE_DIM];
  int8_t task_logits[AUTOROLE_TASK_DIM];
  RoleLatentAction action;
  Role role;
};

void autorole_init(AutoRoleState* st);
void autorole_step(AutoRoleState* st, const int8_t* sensor, const uint8_t* sensor_mask, const Mailbox* mailbox);
const char* autorole_kernel_name();
const char* autorole_quant_contract_name();
int autorole_kernel_scratch_bytes();
int autorole_activation_workspace_bytes();
int autorole_inference_scratch_bytes();
